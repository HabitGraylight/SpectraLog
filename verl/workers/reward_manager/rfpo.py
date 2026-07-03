# Copyright 2026 RFPO contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def _cfg_get(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


@dataclass
class RFPOResult:
    reward: torch.Tensor
    metrics: dict[str, torch.Tensor]


@dataclass
class ReasoningTrajectoryGraph:
    nodes: torch.Tensor
    temporal_edges: torch.Tensor
    success_anchors: torch.Tensor
    recent_anchors: torch.Tensor
    anchor_nodes: torch.Tensor
    d_success: torch.Tensor
    core_mask: torch.Tensor
    frontier_mask: torch.Tensor
    off_mask: torch.Tensor


class StepEmbeddingBank:
    def __init__(self, max_size: int = 4096):
        self.max_size = int(max_size)
        self.embeds: torch.Tensor | None = None

    @property
    def size(self) -> int:
        return 0 if self.embeds is None else int(self.embeds.size(0))

    def add(self, embeds: torch.Tensor) -> None:
        if embeds.numel() == 0:
            return
        embeds = torch.nn.functional.normalize(embeds.detach().float().cpu(), dim=-1)
        if self.embeds is None:
            self.embeds = embeds[-self.max_size :]
        else:
            self.embeds = torch.cat([self.embeds, embeds], dim=0)[-self.max_size :]

    def sample(self, max_items: int) -> torch.Tensor:
        if self.embeds is None:
            return torch.empty(0)
        if self.embeds.size(0) <= max_items:
            return self.embeds
        idx = torch.linspace(0, self.embeds.size(0) - 1, steps=max_items).long()
        return self.embeds[idx]


class ScalarBank:
    def __init__(self, max_size: int = 4096):
        self.max_size = int(max_size)
        self.values: torch.Tensor | None = None

    @property
    def size(self) -> int:
        return 0 if self.values is None else int(self.values.numel())

    def add(self, values: torch.Tensor) -> None:
        values = values.detach().float().cpu().reshape(-1)
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return
        if self.values is None:
            self.values = values[-self.max_size :]
        else:
            self.values = torch.cat([self.values, values], dim=0)[-self.max_size :]

    def quantile(self, low_q: float, high_q: float) -> tuple[float, float] | None:
        if self.values is None or self.values.numel() < 8:
            return None
        return torch.quantile(self.values, low_q).item(), torch.quantile(self.values, high_q).item()


class RicciFrontierReward:
    """Graph-geometric RFPO reward over step trajectory graphs."""

    def __init__(self, config: Any):
        self.config = config
        self.enable = bool(_cfg_get(config, "enable", False))
        self.diagnostic_only = bool(_cfg_get(config, "diagnostic_only", True))
        self.beta = float(_cfg_get(config, "beta", 0.05))
        self.lambda_invalid = float(_cfg_get(config, "lambda_invalid", 0.05))
        self.gamma_degen = float(_cfg_get(config, "gamma_degen", 0.0))
        self.group_uncertainty_floor = float(_cfg_get(config, "group_uncertainty_floor", 0.0))
        self.min_success_bank_size = int(_cfg_get(config, "min_success_bank_size", 128))
        self.min_curvature_bank_size = int(_cfg_get(config, "min_curvature_bank_size", 32))
        self.bank_warmup_steps = int(_cfg_get(config, "bank_warmup_steps", 0))
        self.bank = StepEmbeddingBank(max_size=int(_cfg_get(config, "success_bank_size", 4096)))
        self.recent_bank = StepEmbeddingBank(max_size=int(_cfg_get(config, "recent_bank_size", 1024)))
        self.curvature_bank = ScalarBank(max_size=int(_cfg_get(config, "curvature_bank_size", 4096)))
        self.local_bank_sample = int(_cfg_get(config, "local_bank_sample", 256))
        self.recent_bank_sample = int(_cfg_get(config, "recent_bank_sample", 128))
        self.knn_k = int(_cfg_get(config, "knn_k", 4))
        self.q_low = float(_cfg_get(config, "q_low", 0.20))
        self.q_high = float(_cfg_get(config, "q_high", 0.80))
        self.kappa_low = float(_cfg_get(config, "kappa_low", -0.5))
        self.kappa_high = float(_cfg_get(config, "kappa_high", 0.5))
        self.kappa_q_low = float(_cfg_get(config, "kappa_q_low", 0.10))
        self.kappa_q_high = float(_cfg_get(config, "kappa_q_high", 0.90))
        self.sinkhorn_iters = int(_cfg_get(config, "sinkhorn_iters", 12))
        self.sinkhorn_epsilon = float(_cfg_get(config, "sinkhorn_epsilon", 0.05))
        self.success_threshold = float(_cfg_get(config, "success_threshold", 0.5))
        self.num_updates = 0

    @staticmethod
    def _cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.normalize(x.float(), dim=-1)
        y = torch.nn.functional.normalize(y.float(), dim=-1)
        return (1.0 - x @ y.t()).clamp_min(0.0)

    def _bank_thresholds(self, success_anchors: torch.Tensor) -> tuple[float, float]:
        if success_anchors.size(0) < 3:
            return 0.0, 1.0
        dist = self._cosine_distance(success_anchors, success_anchors)
        dist.fill_diagonal_(float("inf"))
        nn_dist = dist.min(dim=1).values
        nn_dist = nn_dist[torch.isfinite(nn_dist)]
        if nn_dist.numel() == 0:
            return 0.0, 1.0
        low = torch.quantile(nn_dist, self.q_low).item()
        high = torch.quantile(nn_dist, self.q_high).item()
        return low, max(high, low + 1e-4)

    def _curvature_band(self) -> tuple[float, float]:
        dynamic_band = self.curvature_bank.quantile(self.kappa_q_low, self.kappa_q_high)
        if dynamic_band is None:
            return self.kappa_low, self.kappa_high
        low, high = dynamic_band
        return low, max(high, low + 1e-4)

    def _sinkhorn_w1(self, cost: torch.Tensor) -> torch.Tensor:
        if cost.numel() == 0:
            return cost.new_tensor(0.0)
        n, m = cost.shape
        a = cost.new_full((n,), 1.0 / max(n, 1))
        b = cost.new_full((m,), 1.0 / max(m, 1))
        kernel = torch.exp(-cost / max(self.sinkhorn_epsilon, 1e-6)).clamp_min(1e-12)
        u = torch.ones_like(a)
        v = torch.ones_like(b)
        for _ in range(self.sinkhorn_iters):
            u = a / (kernel @ v).clamp_min(1e-12)
            v = b / (kernel.t() @ u).clamp_min(1e-12)
        transport = u[:, None] * kernel * v[None, :]
        return (transport * cost).sum()

    def _edge_kappa(self, u: torch.Tensor, v: torch.Tensor, local_nodes: torch.Tensor) -> torch.Tensor:
        if local_nodes.size(0) <= 2:
            return u.new_tensor(0.0)
        k = min(self.knn_k, local_nodes.size(0))
        du = self._cosine_distance(u[None, :], local_nodes).squeeze(0)
        dv = self._cosine_distance(v[None, :], local_nodes).squeeze(0)
        nu = local_nodes[torch.topk(du, k=k, largest=False).indices]
        nv = local_nodes[torch.topk(dv, k=k, largest=False).indices]
        cost = self._cosine_distance(nu, nv)
        base = self._cosine_distance(u[None, :], v[None, :]).reshape(()).clamp_min(1e-4)
        return 1.0 - self._sinkhorn_w1(cost) / base

    def _build_graph(self, nodes: torch.Tensor, success_anchors: torch.Tensor, recent_anchors: torch.Tensor, low: float, high: float) -> ReasoningTrajectoryGraph:
        if nodes.size(0) > 1:
            src = torch.arange(nodes.size(0) - 1, dtype=torch.long)
            temporal_edges = torch.stack([src, src + 1], dim=1)
        else:
            temporal_edges = torch.empty((0, 2), dtype=torch.long)
        if recent_anchors.numel() > 0:
            anchor_nodes = torch.cat([success_anchors, recent_anchors, nodes], dim=0)
        else:
            anchor_nodes = torch.cat([success_anchors, nodes], dim=0)
        d_success = self._cosine_distance(nodes, success_anchors).min(dim=1).values
        core = d_success < low
        frontier = (d_success >= low) & (d_success <= high)
        off = d_success > high
        return ReasoningTrajectoryGraph(
            nodes=nodes,
            temporal_edges=temporal_edges,
            success_anchors=success_anchors,
            recent_anchors=recent_anchors,
            anchor_nodes=anchor_nodes,
            d_success=d_success,
            core_mask=core,
            frontier_mask=frontier,
            off_mask=off,
        )

    def _degen_score(self, step_mask: torch.Tensor) -> torch.Tensor:
        valid_steps = step_mask.float().sum(dim=1)
        empty_ratio = 1.0 - (valid_steps / step_mask.size(1)).clamp(0.0, 1.0)
        too_short = (valid_steps <= 1).float()
        return 0.5 * empty_ratio + 0.5 * too_short

    def _group_uncertainty(self, task_scores: torch.Tensor, group_ids: Any | None) -> torch.Tensor:
        is_pass = (task_scores.float() > self.success_threshold).float()
        if group_ids is None:
            p = is_pass.mean()
            return torch.full_like(is_pass, p * (1.0 - p))
        ids = [str(x) for x in group_ids]
        out = torch.zeros_like(is_pass)
        for gid in sorted(set(ids)):
            idx = torch.tensor([i for i, item in enumerate(ids) if item == gid], dtype=torch.long)
            p = is_pass[idx].mean()
            out[idx] = p * (1.0 - p)
        return out

    def _zero_result(self, batch_size: int, device: torch.device | None = None) -> RFPOResult:
        device = device or torch.device("cpu")
        zeros = torch.zeros(batch_size, dtype=torch.float32, device=device)
        metrics = {
            "rfpo_reward": zeros,
            "rfpo_frontier": zeros,
            "rfpo_invalid": zeros,
            "rfpo_degen": zeros,
            "rfpo_geo_advantage": zeros,
            "rfpo_geo_progress": zeros,
            "rfpo_geo_valid_transition": zeros,
            "rfpo_geo_frontier_expansion": zeros,
            "rfpo_geo_off_recovery": zeros,
            "rfpo_geo_effective_progress": zeros,
            "rfpo_geo_off_drift": zeros,
            "rfpo_geo_trust_gate": zeros,
            "rfpo_geo_trust_advantage": zeros,
            "rfpo_frontier_ratio": zeros,
            "rfpo_core_ratio": zeros,
            "rfpo_off_ratio": zeros,
            "rfpo_kappa_mean": zeros,
            "rfpo_kappa_min": zeros,
            "rfpo_kappa_std": zeros,
            "rfpo_curvature_violation": zeros,
            "rfpo_bank_size": torch.full_like(zeros, float(self.bank.size)),
            "rfpo_recent_bank_size": torch.full_like(zeros, float(self.recent_bank.size)),
            "rfpo_curvature_bank_size": torch.full_like(zeros, float(self.curvature_bank.size)),
            "rfpo_group_pass_rate": zeros,
        }
        return RFPOResult(reward=zeros, metrics=metrics)

    def compute(self, data: Any, task_scores: torch.Tensor, group_ids: Any | None = None) -> RFPOResult:
        batch_size = int(task_scores.numel())
        if not self.enable or "rfpo_step_embeds" not in data.batch or "rfpo_step_mask" not in data.batch:
            return self._zero_result(batch_size, task_scores.device)

        self.num_updates += 1
        step_embeds = data.batch["rfpo_step_embeds"].detach().float().cpu()
        step_mask = data.batch["rfpo_step_mask"].detach().bool().cpu()
        step_embeds = torch.nn.functional.normalize(step_embeds, dim=-1)
        scores_cpu = task_scores.detach().float().cpu()

        success_anchors = self.bank.sample(self.local_bank_sample)
        recent_anchors = self.recent_bank.sample(self.recent_bank_sample)
        if success_anchors.size(0) < 2:
            self._update_banks(step_embeds, step_mask, scores_cpu, [])
            return self._zero_result(batch_size, task_scores.device)

        low, high = self._bank_thresholds(success_anchors)
        kappa_low, kappa_high = self._curvature_band()
        group_uncertainty = self._group_uncertainty(scores_cpu, group_ids)
        degen = self._degen_score(step_mask)
        success_frontier_kappas = []

        per_sample = {key: [] for key in [
            "rfpo_frontier",
            "rfpo_invalid",
            "rfpo_frontier_ratio",
            "rfpo_core_ratio",
            "rfpo_off_ratio",
            "rfpo_kappa_mean",
            "rfpo_kappa_min",
            "rfpo_kappa_std",
            "rfpo_curvature_violation",
            "rfpo_geo_advantage",
            "rfpo_geo_progress",
            "rfpo_geo_valid_transition",
            "rfpo_geo_frontier_expansion",
            "rfpo_geo_off_recovery",
            "rfpo_geo_effective_progress",
            "rfpo_geo_off_drift",
            "rfpo_geo_trust_gate",
            "rfpo_geo_trust_advantage",
        ]}

        for i in range(batch_size):
            z = step_embeds[i][step_mask[i]]
            if z.size(0) == 0:
                for key in per_sample:
                    per_sample[key].append(torch.tensor(0.0))
                continue

            graph = self._build_graph(z, success_anchors, recent_anchors, low, high)
            kappas = []
            violations = []
            valid_curvatures = []
            invalid_terms = []
            for edge in graph.temporal_edges:
                src, dst = int(edge[0].item()), int(edge[1].item())
                kappa = self._edge_kappa(graph.nodes[src], graph.nodes[dst], graph.anchor_nodes)
                band_penalty = torch.relu(torch.tensor(kappa_low) - kappa) + torch.relu(kappa - torch.tensor(kappa_high))
                valid_curvatures.append(torch.exp(-band_penalty))
                invalid_terms.append(graph.off_mask[src].float() + band_penalty)
                kappas.append(kappa)
                violations.append((band_penalty > 0).float())
                if scores_cpu[i] > self.success_threshold and graph.frontier_mask[src]:
                    success_frontier_kappas.append(kappa)

            if kappas:
                kappas_t = torch.stack(kappas)
                valid_t = torch.stack(valid_curvatures)
                invalid_t = torch.stack(invalid_terms)
                edge_src = graph.temporal_edges[:, 0]
                edge_dst = graph.temporal_edges[:, 1]
                edge_frontier = graph.frontier_mask[edge_src].float()
                edge_core = graph.core_mask[edge_src].float()
                edge_off = graph.off_mask[edge_src].float()
                dst_frontier = graph.frontier_mask[edge_dst].float()
                dst_nonoff = (~graph.off_mask[edge_dst]).float()
                d_progress = (graph.d_success[edge_src] - graph.d_success[edge_dst]) / max(high - low, 1e-4)
                progress = d_progress.clamp(-1.0, 1.0)
                valid_transition = valid_t
                frontier_expansion = ((edge_core + edge_frontier).clamp(0.0, 1.0) * dst_frontier * valid_t)
                off_recovery = (edge_off * dst_nonoff * valid_t)
                off_drift = (edge_off * (1.0 - dst_nonoff))
                positive_progress = progress.clamp_min(0.0)
                curvature_ok = 1.0 - torch.stack(violations)
                trust_gate = valid_t * curvature_ok * (1.0 - off_drift)
                effective_progress = positive_progress * trust_gate * dst_nonoff
                frontier_trust = frontier_expansion * positive_progress
                off_recovery_trust = off_recovery * positive_progress
                bad_regression = (-progress).clamp_min(0.0) * (edge_off + (1.0 - dst_nonoff) + (1.0 - valid_t)).clamp(0.0, 1.0)
                frontier_reward = (edge_frontier * valid_t).mean()
                invalid_score = invalid_t.mean()
                geo_progress = progress.mean()
                geo_valid_transition = valid_transition.mean()
                geo_frontier_expansion = frontier_expansion.mean()
                geo_off_recovery = off_recovery.mean()
                geo_effective_progress = effective_progress.mean()
                geo_off_drift = off_drift.mean()
                geo_trust_gate = trust_gate.mean()
                geo_advantage = (
                    0.45 * progress.mean()
                    + 0.25 * geo_frontier_expansion
                    + 0.20 * geo_off_recovery
                    + 0.10 * geo_valid_transition
                    - 0.35 * graph.off_mask.float().mean()
                    - 0.20 * torch.stack(violations).mean()
                    - 0.15 * off_drift.mean()
                ).clamp(-1.0, 1.0)
                geo_trust_advantage = (
                    0.50 * geo_effective_progress
                    + 0.20 * frontier_trust.mean()
                    + 0.15 * off_recovery_trust.mean()
                    + 0.10 * geo_valid_transition
                    - 0.25 * graph.off_mask.float().mean()
                    - 0.30 * torch.stack(violations).mean()
                    - 0.30 * geo_off_drift
                    - 0.20 * bad_regression.mean()
                ).clamp(-1.0, 1.0)
                kappa_mean = kappas_t.mean()
                kappa_min = kappas_t.min()
                kappa_std = kappas_t.std(unbiased=False)
                curvature_violation = torch.stack(violations).mean()
            else:
                frontier_reward = torch.tensor(0.0)
                invalid_score = graph.off_mask.float().mean()
                geo_progress = torch.tensor(0.0)
                geo_valid_transition = torch.tensor(0.0)
                geo_frontier_expansion = torch.tensor(0.0)
                geo_off_recovery = torch.tensor(0.0)
                geo_effective_progress = torch.tensor(0.0)
                geo_off_drift = torch.tensor(0.0)
                geo_trust_gate = torch.tensor(0.0)
                geo_advantage = (-0.35 * graph.off_mask.float().mean()).clamp(-1.0, 1.0)
                geo_trust_advantage = (-0.25 * graph.off_mask.float().mean()).clamp(-1.0, 1.0)
                kappa_mean = torch.tensor(0.0)
                kappa_min = torch.tensor(0.0)
                kappa_std = torch.tensor(0.0)
                curvature_violation = torch.tensor(0.0)

            per_sample["rfpo_frontier"].append(frontier_reward)
            per_sample["rfpo_invalid"].append(invalid_score)
            per_sample["rfpo_frontier_ratio"].append(graph.frontier_mask.float().mean())
            per_sample["rfpo_core_ratio"].append(graph.core_mask.float().mean())
            per_sample["rfpo_off_ratio"].append(graph.off_mask.float().mean())
            per_sample["rfpo_kappa_mean"].append(kappa_mean)
            per_sample["rfpo_kappa_min"].append(kappa_min)
            per_sample["rfpo_kappa_std"].append(kappa_std)
            per_sample["rfpo_curvature_violation"].append(curvature_violation)
            per_sample["rfpo_geo_advantage"].append(geo_advantage)
            per_sample["rfpo_geo_progress"].append(geo_progress)
            per_sample["rfpo_geo_valid_transition"].append(geo_valid_transition)
            per_sample["rfpo_geo_frontier_expansion"].append(geo_frontier_expansion)
            per_sample["rfpo_geo_off_recovery"].append(geo_off_recovery)
            per_sample["rfpo_geo_effective_progress"].append(geo_effective_progress)
            per_sample["rfpo_geo_off_drift"].append(geo_off_drift)
            per_sample["rfpo_geo_trust_gate"].append(geo_trust_gate)
            per_sample["rfpo_geo_trust_advantage"].append(geo_trust_advantage)

        metrics = {key: torch.stack(vals).float() for key, vals in per_sample.items()}
        metrics["rfpo_degen"] = degen.float()
        metrics["rfpo_group_pass_rate"] = group_uncertainty.float()
        reward_gate = group_uncertainty.clamp_min(self.group_uncertainty_floor)
        metrics["rfpo_group_reward_gate"] = reward_gate.float()
        ready = (
            self.bank.size >= self.min_success_bank_size
            and self.curvature_bank.size >= self.min_curvature_bank_size
            and self.num_updates > self.bank_warmup_steps
        )
        rfpo_reward_raw = (
            self.beta * reward_gate * metrics["rfpo_frontier"]
            - self.lambda_invalid * metrics["rfpo_invalid"]
            - self.gamma_degen * degen
        )
        rfpo_reward = rfpo_reward_raw
        if self.diagnostic_only or not ready:
            rfpo_reward = torch.zeros_like(rfpo_reward)
        metrics["rfpo_reward_raw"] = rfpo_reward_raw
        metrics["rfpo_reward"] = rfpo_reward
        metrics["rfpo_bank_size"] = torch.full_like(rfpo_reward, float(self.bank.size))
        metrics["rfpo_recent_bank_size"] = torch.full_like(rfpo_reward, float(self.recent_bank.size))
        metrics["rfpo_curvature_bank_size"] = torch.full_like(rfpo_reward, float(self.curvature_bank.size))

        self._update_banks(step_embeds, step_mask, scores_cpu, success_frontier_kappas)
        return RFPOResult(reward=rfpo_reward.to(task_scores.device), metrics=metrics)

    def _update_banks(
        self,
        step_embeds: torch.Tensor,
        step_mask: torch.Tensor,
        scores_cpu: torch.Tensor,
        success_frontier_kappas: list[torch.Tensor],
    ) -> None:
        success_mask = scores_cpu > self.success_threshold
        if success_mask.any():
            self.bank.add(step_embeds[success_mask][step_mask[success_mask]])
        self.recent_bank.add(step_embeds[step_mask])
        if success_frontier_kappas:
            self.curvature_bank.add(torch.stack(success_frontier_kappas))
