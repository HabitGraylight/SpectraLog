# Copyright 2026 R2-GRPO contributors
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
class R2AdvantageResult:
    advantages: torch.Tensor
    weights: torch.Tensor
    metrics: dict[str, float]


def _as_sample_scalar(value: torch.Tensor | None, batch_size: int, device: torch.device, default: float = 0.0) -> torch.Tensor:
    if value is None:
        return torch.full((batch_size,), default, dtype=torch.float32, device=device)
    value = value.to(device=device).float()
    if value.dim() == 1:
        return value
    if value.dim() == 2:
        mask = torch.isfinite(value).float()
        denom = mask.sum(dim=-1).clamp_min(1.0)
        return (value.nan_to_num(0.0) * mask).sum(dim=-1) / denom
    return value.reshape(batch_size, -1).mean(dim=-1)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    denom = mask.float().sum().clamp_min(1.0)
    return ((x.float() * mask.float()).sum() / denom).detach().item()


_ADAPTIVE_TRUST_STATE: dict[str, float] = {}


def _unit_interval(value: float, midpoint: float, width: float) -> float:
    width = max(float(width), 1.0e-6)
    return max(0.0, min(1.0, 0.5 + 0.5 * (float(value) - float(midpoint)) / width))


def _ema_update(name: str, value: float, beta: float) -> float:
    beta = max(0.0, min(0.999, float(beta)))
    if name not in _ADAPTIVE_TRUST_STATE:
        _ADAPTIVE_TRUST_STATE[name] = float(value)
    else:
        _ADAPTIVE_TRUST_STATE[name] = beta * _ADAPTIVE_TRUST_STATE[name] + (1.0 - beta) * float(value)
    return _ADAPTIVE_TRUST_STATE[name]


def apply_r2_advantage_weight(batch: Any, config: Any, global_step: int | None = None) -> R2AdvantageResult:
    """Apply R2-GRPO advantage modulation without changing advantage signs.

    This is intentionally conservative: without explorer-provided sample_type and
    exploration_gap fields, every sample is treated as normal rollout with zero gap,
    so the function becomes a no-op plus metrics.
    """

    advantages = batch.batch["advantages"]
    response_mask = batch.batch["response_mask"].float()
    device = advantages.device
    batch_size = advantages.size(0)

    beta_positive = float(_cfg_get(config, "beta_positive", 0.03))
    lambda_invalid = float(_cfg_get(config, "lambda_invalid", 0.05))
    weight_min = float(_cfg_get(config, "weight_min", 1.0))
    weight_max = float(_cfg_get(config, "weight_max", 1.05))
    gap_max = float(_cfg_get(config, "gap_max", 2.0))
    use_negative_invalid_weight = bool(_cfg_get(config, "use_negative_invalid_weight", False))
    require_ricci_valid = bool(_cfg_get(config, "require_ricci_valid", True))
    ricci_valid_fallback = float(_cfg_get(config, "ricci_valid_fallback", 1.0))
    quality_gate = bool(_cfg_get(config, "quality_gate", False))
    quality_min_delta = float(_cfg_get(config, "quality_min_delta", 0.0))
    quality_min_score_raw = _cfg_get(config, "quality_min_score", None)
    quality_min_score = None if quality_min_score_raw is None else float(quality_min_score_raw)
    suppress_bad_explore = bool(_cfg_get(config, "suppress_bad_explore", False))
    bad_explore_weight = float(_cfg_get(config, "bad_explore_weight", 0.0))
    penalize_bad_offmanifold = bool(_cfg_get(config, "penalize_bad_offmanifold", False))
    bad_offmanifold_weight = float(_cfg_get(config, "bad_offmanifold_weight", bad_explore_weight))
    bad_offmanifold_score_max = float(_cfg_get(config, "bad_offmanifold_score_max", 0.0))
    bad_offmanifold_invalid_min = float(_cfg_get(config, "bad_offmanifold_invalid_min", 0.5))
    contrastive_ricci_enable = bool(_cfg_get(config, "contrastive_ricci_enable", False))
    contrastive_frontier_bonus = float(_cfg_get(config, "contrastive_frontier_bonus", 0.04))
    contrastive_frontier_min = float(_cfg_get(config, "contrastive_frontier_min", 0.45))
    contrastive_off_lambda = float(_cfg_get(config, "contrastive_off_lambda", 0.20))
    contrastive_invalid_min = float(_cfg_get(config, "contrastive_invalid_min", 0.35))
    contrastive_score_max = float(_cfg_get(config, "contrastive_score_max", 0.0))
    contrastive_delta_max = float(_cfg_get(config, "contrastive_delta_max", -1.0e-6))
    contrastive_start_step = int(_cfg_get(config, "contrastive_start_step", 0))
    contrastive_continuous_frontier = bool(_cfg_get(config, "contrastive_continuous_frontier", False))
    contrastive_length_guard = bool(_cfg_get(config, "contrastive_length_guard", False))
    contrastive_clip_ratio = float(_cfg_get(config, "contrastive_clip_ratio", 0.98))
    contrastive_length_penalty = float(_cfg_get(config, "contrastive_length_penalty", 0.0))
    novelty_bonus_enable = bool(_cfg_get(config, "novelty_bonus_enable", False))
    novelty_min_gap = float(_cfg_get(config, "novelty_min_gap", 0.0))
    novelty_bonus = float(_cfg_get(config, "novelty_bonus", 0.0))
    novelty_ricci_min = float(_cfg_get(config, "novelty_ricci_min", 0.0))
    adaptive_ricci_enable = bool(_cfg_get(config, "adaptive_ricci_enable", False))
    adaptive_start_step = int(_cfg_get(config, "adaptive_start_step", 0))
    adaptive_ramp_steps = max(1, int(_cfg_get(config, "adaptive_ramp_steps", 1)))
    adaptive_success_threshold = float(_cfg_get(config, "adaptive_success_threshold", 1.1))
    adaptive_success_ramp = max(1.0e-6, float(_cfg_get(config, "adaptive_success_ramp", 0.1)))
    adaptive_final_fallback = float(_cfg_get(config, "adaptive_final_fallback", ricci_valid_fallback))
    frontier_expansion_enable = bool(_cfg_get(config, "frontier_expansion_enable", False))
    frontier_expansion_alpha = float(_cfg_get(config, "frontier_expansion_alpha", 0.0))
    frontier_expansion_start_step = int(_cfg_get(config, "frontier_expansion_start_step", 0))
    frontier_expansion_ramp_steps = max(1, int(_cfg_get(config, "frontier_expansion_ramp_steps", 1)))
    frontier_expansion_max_abs = float(_cfg_get(config, "frontier_expansion_max_abs", 1.0))
    frontier_expansion_center_by_group = bool(_cfg_get(config, "frontier_expansion_center_by_group", True))
    frontier_expansion_normalize = bool(_cfg_get(config, "frontier_expansion_normalize", False))
    frontier_expansion_apply_to_all = bool(_cfg_get(config, "frontier_expansion_apply_to_all", True))
    frontier_expansion_explore_scale = float(_cfg_get(config, "frontier_expansion_explore_scale", 1.0))
    frontier_trust_region_enable = bool(_cfg_get(config, "frontier_trust_region_enable", False))
    frontier_trust_use_trust_advantage = bool(_cfg_get(config, "frontier_trust_use_trust_advantage", True))
    frontier_trust_min_progress = float(_cfg_get(config, "frontier_trust_min_progress", 0.0))
    frontier_trust_progress_penalty = float(_cfg_get(config, "frontier_trust_progress_penalty", 0.20))
    frontier_trust_length_penalty = float(_cfg_get(config, "frontier_trust_length_penalty", 0.10))
    frontier_trust_off_drift_penalty = float(_cfg_get(config, "frontier_trust_off_drift_penalty", 0.20))
    frontier_trust_curvature_penalty = float(_cfg_get(config, "frontier_trust_curvature_penalty", 0.10))
    adaptive_trust_enable = bool(_cfg_get(config, "adaptive_trust_enable", False))
    adaptive_trust_ema_beta = float(_cfg_get(config, "adaptive_trust_ema_beta", 0.92))
    adaptive_trust_alpha_min = float(_cfg_get(config, "adaptive_trust_alpha_min", 0.08))
    adaptive_trust_alpha_max = float(_cfg_get(config, "adaptive_trust_alpha_max", frontier_expansion_alpha))
    adaptive_trust_success_mid = float(_cfg_get(config, "adaptive_trust_success_mid", 0.18))
    adaptive_trust_success_width = float(_cfg_get(config, "adaptive_trust_success_width", 0.18))
    adaptive_trust_gate_mid = float(_cfg_get(config, "adaptive_trust_gate_mid", 0.55))
    adaptive_trust_gate_width = float(_cfg_get(config, "adaptive_trust_gate_width", 0.25))
    adaptive_trust_progress_mid = float(_cfg_get(config, "adaptive_trust_progress_mid", 0.10))
    adaptive_trust_progress_width = float(_cfg_get(config, "adaptive_trust_progress_width", 0.18))
    adaptive_trust_target_length_clip = float(_cfg_get(config, "adaptive_trust_target_length_clip", 0.25))
    adaptive_trust_target_off_drift = float(_cfg_get(config, "adaptive_trust_target_off_drift", 0.10))
    adaptive_trust_target_curvature = float(_cfg_get(config, "adaptive_trust_target_curvature", 0.16))
    adaptive_trust_pressure_width = float(_cfg_get(config, "adaptive_trust_pressure_width", 0.20))
    adaptive_trust_max_pressure = float(_cfg_get(config, "adaptive_trust_max_pressure", 1.50))
    adaptive_trust_pressure_gate_enable = bool(_cfg_get(config, "adaptive_trust_pressure_gate_enable", False))
    adaptive_trust_pressure_gate_strength = float(_cfg_get(config, "adaptive_trust_pressure_gate_strength", 0.70))
    adaptive_trust_pressure_gate_floor = float(_cfg_get(config, "adaptive_trust_pressure_gate_floor", 0.35))
    adaptive_trust_len_pressure_weight = float(_cfg_get(config, "adaptive_trust_len_pressure_weight", 0.25))
    adaptive_trust_off_pressure_weight = float(_cfg_get(config, "adaptive_trust_off_pressure_weight", 0.35))
    adaptive_trust_curv_pressure_weight = float(_cfg_get(config, "adaptive_trust_curv_pressure_weight", 0.40))

    sample_type = _as_sample_scalar(batch.batch.get("sample_type", None), batch_size, device, default=0.0)
    explore = sample_type > 0.5
    gap = _as_sample_scalar(batch.batch.get("exploration_gap", None), batch_size, device, default=0.0).clamp(0.0, gap_max)
    ricci_valid = _as_sample_scalar(batch.batch.get("ricci_valid", None), batch_size, device, default=0.0).clamp(0.0, 1.0)
    ricci_invalid = _as_sample_scalar(batch.batch.get("ricci_invalid", None), batch_size, device, default=0.0).clamp(0.0, 1.0)
    quality_delta = _as_sample_scalar(batch.batch.get("r2_quality_delta", None), batch_size, device, default=0.0)
    quality_has_pair = _as_sample_scalar(batch.batch.get("r2_quality_has_pair", None), batch_size, device, default=0.0)
    task_score = _as_sample_scalar(batch.batch.get("r2_task_score", None), batch_size, device, default=0.0)
    geo_adv = _as_sample_scalar(batch.batch.get("rfpo_geo_advantage", None), batch_size, device, default=0.0).clamp(
        -frontier_expansion_max_abs, frontier_expansion_max_abs
    )
    geo_progress = _as_sample_scalar(batch.batch.get("rfpo_geo_progress", None), batch_size, device, default=0.0)
    geo_frontier_expansion = _as_sample_scalar(batch.batch.get("rfpo_geo_frontier_expansion", None), batch_size, device, default=0.0)
    geo_off_recovery = _as_sample_scalar(batch.batch.get("rfpo_geo_off_recovery", None), batch_size, device, default=0.0)
    geo_valid_transition = _as_sample_scalar(batch.batch.get("rfpo_geo_valid_transition", None), batch_size, device, default=0.0)
    geo_trust_advantage = _as_sample_scalar(batch.batch.get("rfpo_geo_trust_advantage", None), batch_size, device, default=0.0)
    geo_effective_progress = _as_sample_scalar(batch.batch.get("rfpo_geo_effective_progress", None), batch_size, device, default=0.0)
    geo_off_drift = _as_sample_scalar(batch.batch.get("rfpo_geo_off_drift", None), batch_size, device, default=0.0)
    geo_trust_gate = _as_sample_scalar(batch.batch.get("rfpo_geo_trust_gate", None), batch_size, device, default=0.0)
    rfpo_curvature_violation = _as_sample_scalar(batch.batch.get("rfpo_curvature_violation", None), batch_size, device, default=0.0)
    if quality_gate:
        quality_ok = (quality_has_pair > 0.5) & (quality_delta > quality_min_delta)
        if quality_min_score is not None:
            quality_ok = quality_ok & (task_score >= quality_min_score)
    else:
        quality_ok = torch.ones((batch_size,), dtype=torch.bool, device=device)
    if require_ricci_valid:
        ricci_gate_base = ricci_valid
    else:
        ricci_gate_base = torch.maximum(
            ricci_valid,
            torch.full_like(ricci_valid, ricci_valid_fallback),
        ).clamp(0.0, 1.0)

    step_value = 0 if global_step is None else int(global_step)
    adaptive_strength = 1.0
    frontier_step_strength = max(0.0, min(1.0, (step_value - frontier_expansion_start_step) / frontier_expansion_ramp_steps))
    frontier_strength = frontier_expansion_alpha * frontier_step_strength if frontier_expansion_enable else 0.0
    adaptive_trust_reliability = 1.0
    adaptive_len_pressure = 0.0
    adaptive_off_pressure = 0.0
    adaptive_curv_pressure = 0.0
    adaptive_combined_pressure = 0.0
    adaptive_pressure_gate = 0.0
    adaptive_strength_scale = 1.0
    frontier_strength_base = frontier_strength

    if adaptive_ricci_enable:
        step_strength = max(0.0, min(1.0, (step_value - adaptive_start_step) / adaptive_ramp_steps))
        success_rate = task_score.mean().detach().item()
        success_strength = max(0.0, min(1.0, (success_rate - adaptive_success_threshold) / adaptive_success_ramp))
        adaptive_strength = max(step_strength, success_strength)
        delayed_gate_base = torch.maximum(
            ricci_valid,
            torch.full_like(ricci_valid, adaptive_final_fallback),
        ).clamp(0.0, 1.0)
        ricci_gate = (1.0 - adaptive_strength) + adaptive_strength * delayed_gate_base
    else:
        ricci_gate = ricci_gate_base

    sample_adv = (advantages * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp_min(1.0)
    pos = sample_adv > 0
    neg = sample_adv < 0
    response_len = response_mask.sum(dim=-1)
    max_response_len = max(1.0, float(response_mask.size(-1)))
    clipped_or_long = response_len >= (max_response_len * contrastive_clip_ratio)

    if adaptive_trust_enable:
        batch_success = task_score.mean().detach().item()
        batch_trust_gate = geo_trust_gate.mean().detach().item()
        batch_effective_progress = geo_effective_progress.mean().detach().item()
        batch_length_clip = clipped_or_long.float().mean().detach().item()
        batch_off_drift = geo_off_drift.mean().detach().item()
        batch_curvature = rfpo_curvature_violation.mean().detach().item()
        ema_success = _ema_update("success", batch_success, adaptive_trust_ema_beta)
        ema_trust_gate = _ema_update("trust_gate", batch_trust_gate, adaptive_trust_ema_beta)
        ema_effective_progress = _ema_update("effective_progress", batch_effective_progress, adaptive_trust_ema_beta)
        ema_length_clip = _ema_update("length_clip", batch_length_clip, adaptive_trust_ema_beta)
        ema_off_drift = _ema_update("off_drift", batch_off_drift, adaptive_trust_ema_beta)
        ema_curvature = _ema_update("curvature", batch_curvature, adaptive_trust_ema_beta)
        success_phase = _unit_interval(ema_success, adaptive_trust_success_mid, adaptive_trust_success_width)
        geometry_phase = _unit_interval(ema_trust_gate, adaptive_trust_gate_mid, adaptive_trust_gate_width)
        progress_phase = _unit_interval(ema_effective_progress, adaptive_trust_progress_mid, adaptive_trust_progress_width)
        adaptive_trust_reliability = 0.45 * success_phase + 0.35 * geometry_phase + 0.20 * progress_phase
        frontier_strength_base = (
            adaptive_trust_alpha_min
            + (adaptive_trust_alpha_max - adaptive_trust_alpha_min) * adaptive_trust_reliability
        ) if frontier_expansion_enable else 0.0

        def pressure(value: float, target: float) -> float:
            return max(0.0, min(adaptive_trust_max_pressure, (value - target) / max(adaptive_trust_pressure_width, 1.0e-6)))

        adaptive_len_pressure = pressure(ema_length_clip, adaptive_trust_target_length_clip)
        adaptive_off_pressure = pressure(ema_off_drift, adaptive_trust_target_off_drift)
        adaptive_curv_pressure = pressure(ema_curvature, adaptive_trust_target_curvature)
        pressure_weight_sum = max(
            adaptive_trust_len_pressure_weight + adaptive_trust_off_pressure_weight + adaptive_trust_curv_pressure_weight,
            1.0e-6,
        )
        adaptive_combined_pressure = (
            adaptive_trust_len_pressure_weight * adaptive_len_pressure
            + adaptive_trust_off_pressure_weight * adaptive_off_pressure
            + adaptive_trust_curv_pressure_weight * adaptive_curv_pressure
        ) / pressure_weight_sum
        if adaptive_trust_pressure_gate_enable:
            adaptive_pressure_gate = max(0.0, min(1.0, adaptive_combined_pressure / max(adaptive_trust_max_pressure, 1.0e-6)))
            adaptive_strength_scale = max(
                adaptive_trust_pressure_gate_floor,
                1.0 - adaptive_trust_pressure_gate_strength * adaptive_pressure_gate,
            )
        frontier_strength = frontier_strength_base * adaptive_strength_scale
        constraint_floor = 0.30 + 0.70 * adaptive_trust_reliability
        frontier_trust_length_penalty = frontier_trust_length_penalty * constraint_floor * (1.0 + adaptive_len_pressure)
        frontier_trust_off_drift_penalty = frontier_trust_off_drift_penalty * constraint_floor * (1.0 + adaptive_off_pressure)
        frontier_trust_curvature_penalty = frontier_trust_curvature_penalty * constraint_floor * (1.0 + adaptive_curv_pressure)

    geo_adv_raw = geo_adv
    if frontier_trust_region_enable:
        geo_base = geo_trust_advantage if frontier_trust_use_trust_advantage else geo_adv
        progress_deficit = (frontier_trust_min_progress - geo_effective_progress).clamp_min(0.0)
        trust_penalty = (
            frontier_trust_progress_penalty * progress_deficit
            + frontier_trust_length_penalty * clipped_or_long.float()
            + frontier_trust_off_drift_penalty * geo_off_drift
            + frontier_trust_curvature_penalty * rfpo_curvature_violation
        )
        geo_adv = (geo_base - trust_penalty).clamp(-frontier_expansion_max_abs, frontier_expansion_max_abs)

    sample_weight = torch.ones((batch_size,), dtype=advantages.dtype, device=device)
    pos_explore = pos & explore & quality_ok
    bad_explore = explore & ~quality_ok
    bad_offmanifold = bad_explore & (task_score <= bad_offmanifold_score_max) & (ricci_invalid >= bad_offmanifold_invalid_min)
    paired_explore = explore & (quality_has_pair > 0.5)
    contrastive_active = contrastive_ricci_enable and (step_value >= contrastive_start_step)
    good_frontier_floor = novelty_ricci_min if contrastive_continuous_frontier else contrastive_frontier_min
    contrastive_good_frontier = pos & paired_explore & quality_ok & (ricci_valid >= good_frontier_floor)
    if contrastive_length_guard:
        contrastive_good_frontier = contrastive_good_frontier & ~clipped_or_long
    contrastive_bad_off = (
        neg
        & paired_explore
        & (task_score <= contrastive_score_max)
        & (quality_delta <= contrastive_delta_max)
        & ((ricci_invalid >= contrastive_invalid_min) | (contrastive_length_guard & clipped_or_long))
    )
    novelty_good = (
        novelty_bonus_enable
        & contrastive_good_frontier
        & (gap >= novelty_min_gap)
        & (ricci_valid >= novelty_ricci_min)
    )
    if contrastive_active:
        if contrastive_bad_off.any():
            off_weight = 1.0 + contrastive_off_lambda * ricci_invalid[contrastive_bad_off]
            if contrastive_length_guard and contrastive_length_penalty > 0.0:
                off_weight = off_weight + contrastive_length_penalty * clipped_or_long[contrastive_bad_off].float()
            sample_weight[contrastive_bad_off] = off_weight
        if contrastive_good_frontier.any():
            frontier_bonus = contrastive_frontier_bonus * ricci_valid[contrastive_good_frontier]
            if not contrastive_continuous_frontier:
                frontier_bonus = torch.where(
                    ricci_valid[contrastive_good_frontier] >= contrastive_frontier_min,
                    frontier_bonus,
                    torch.zeros_like(frontier_bonus),
                )
            novelty = torch.zeros_like(frontier_bonus)
            if novelty_bonus_enable:
                novelty = novelty_bonus * torch.clamp(gap[contrastive_good_frontier] - novelty_min_gap, min=0.0)
            sample_weight[contrastive_good_frontier] = 1.0 + beta_positive * gap[contrastive_good_frontier] + frontier_bonus + novelty
    else:
        if penalize_bad_offmanifold and bad_offmanifold.any():
            sample_weight[bad_offmanifold] = bad_offmanifold_weight
        elif suppress_bad_explore and bad_explore.any():
            sample_weight[bad_explore] = bad_explore_weight
        if pos_explore.any():
            if penalize_bad_offmanifold:
                sample_weight[pos_explore] = 1.0 + beta_positive * gap[pos_explore]
            else:
                sample_weight[pos_explore] = 1.0 + beta_positive * gap[pos_explore] * ricci_gate[pos_explore]
    if use_negative_invalid_weight and neg.any():
        sample_weight[neg] = 1.0 + lambda_invalid * ricci_invalid[neg]

    sample_weight = sample_weight.clamp(weight_min, weight_max).detach()
    weights = sample_weight.unsqueeze(-1) * response_mask
    advantages_weighted = advantages * sample_weight.unsqueeze(-1)

    geo_centered = geo_adv
    if frontier_expansion_center_by_group and hasattr(batch, "non_tensor_batch") and "uid" in batch.non_tensor_batch:
        raw_uids = batch.non_tensor_batch["uid"]
        uid_list = [str(x) for x in raw_uids.tolist()] if hasattr(raw_uids, "tolist") else [str(x) for x in raw_uids]
        if len(uid_list) == batch_size:
            centered = geo_adv.clone()
            for uid in sorted(set(uid_list)):
                idx = torch.tensor([i for i, item in enumerate(uid_list) if item == uid], dtype=torch.long, device=device)
                if idx.numel() > 1:
                    centered[idx] = geo_adv[idx] - geo_adv[idx].mean()
            geo_centered = centered
    if frontier_expansion_normalize:
        geo_centered = geo_centered / geo_centered.float().std(unbiased=False).clamp_min(1e-6)
    geo_apply_mask = torch.ones((batch_size,), dtype=torch.float32, device=device) if frontier_expansion_apply_to_all else explore.float()
    geo_apply_mask = torch.where(explore, geo_apply_mask * frontier_expansion_explore_scale, geo_apply_mask)
    geo_term = (frontier_strength * geo_centered * geo_apply_mask).detach()
    advantages_new = advantages_weighted + geo_term.unsqueeze(-1) * response_mask

    sign_before = torch.sign(sample_adv)
    sample_adv_after = (advantages_new * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp_min(1.0)
    sign_after = torch.sign(sample_adv_after)
    sign_flip = ((sign_before != 0) & (sign_after != 0) & (sign_before != sign_after)).float().sum().detach().item()

    explore_mask = explore.float()
    pos_explore_mask = pos_explore.float()
    good_explore = explore & quality_ok
    suppressed_explore = contrastive_bad_off if contrastive_active else (bad_offmanifold if penalize_bad_offmanifold else (bad_explore & explore))
    metrics = {
        "r2/weight_mean": _masked_mean(weights, response_mask),
        "r2/weight_std": weights[response_mask.bool()].float().std(unbiased=False).detach().item() if response_mask.bool().any() else 0.0,
        "r2/weight_explore_pos_mean": (sample_weight * pos_explore_mask).sum().div(pos_explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/explore_ratio": explore_mask.mean().detach().item(),
        "r2/gap_mean": gap.mean().detach().item(),
        "r2/gap_explore_mean": (gap * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/ricci_valid_mean": ricci_valid.mean().detach().item(),
        "r2/ricci_invalid_mean": ricci_invalid.mean().detach().item(),
        "r2/ricci_gate_mean": ricci_gate.mean().detach().item(),
        "r2/ricci_gate_base_mean": ricci_gate_base.mean().detach().item(),
        "r2/adaptive_ricci_enable": float(adaptive_ricci_enable),
        "r2/adaptive_ricci_strength": float(adaptive_strength),
        "r2/adaptive_start_step": float(adaptive_start_step),
        "r2/require_ricci_valid": float(require_ricci_valid),
        "r2/quality_gate": float(quality_gate),
        "r2/quality_min_score": -1.0 if quality_min_score is None else float(quality_min_score),
        "r2/quality_ok_ratio": quality_ok.float().mean().detach().item(),
        "r2/quality_ok_explore_ratio": (good_explore.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/quality_delta_mean": quality_delta.mean().detach().item(),
        "r2/task_score_explore_mean": (task_score * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/bad_explore_ratio": (bad_explore.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/bad_offmanifold_ratio": (bad_offmanifold.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/penalize_bad_offmanifold": float(penalize_bad_offmanifold),
        "r2/bad_offmanifold_invalid_min": float(bad_offmanifold_invalid_min),
        "r2/contrastive_ricci_enable": float(contrastive_ricci_enable),
        "r2/contrastive_active": float(contrastive_active),
        "r2/contrastive_good_frontier_ratio": (contrastive_good_frontier.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/contrastive_bad_off_ratio": (contrastive_bad_off.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/contrastive_frontier_min": float(contrastive_frontier_min),
        "r2/contrastive_invalid_min": float(contrastive_invalid_min),
        "r2/contrastive_off_lambda": float(contrastive_off_lambda),
        "r2/contrastive_start_step": float(contrastive_start_step),
        "r2/contrastive_continuous_frontier": float(contrastive_continuous_frontier),
        "r2/contrastive_length_guard": float(contrastive_length_guard),
        "r2/contrastive_long_ratio": (clipped_or_long.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/novelty_bonus_enable": float(novelty_bonus_enable),
        "r2/novelty_good_ratio": (novelty_good.float() * explore_mask).sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/novelty_min_gap": float(novelty_min_gap),
        "r2/suppressed_explore_ratio": suppressed_explore.float().sum().div(explore_mask.sum().clamp_min(1.0)).detach().item(),
        "r2/frontier_expansion_enable": float(frontier_expansion_enable),
        "r2/frontier_expansion_strength": float(frontier_strength),
        "r2/frontier_expansion_strength_base": float(frontier_strength_base),
        "r2/frontier_expansion_alpha": float(frontier_expansion_alpha),
        "r2/frontier_expansion_start_step": float(frontier_expansion_start_step),
        "r2/geo_adv_mean": geo_adv.mean().detach().item(),
        "r2/geo_adv_std": geo_adv.float().std(unbiased=False).detach().item() if geo_adv.numel() else 0.0,
        "r2/geo_adv_raw_mean": geo_adv_raw.mean().detach().item(),
        "r2/frontier_trust_region_enable": float(frontier_trust_region_enable),
        "r2/frontier_trust_length_penalty": float(frontier_trust_length_penalty),
        "r2/frontier_trust_off_drift_penalty": float(frontier_trust_off_drift_penalty),
        "r2/adaptive_trust_enable": float(adaptive_trust_enable),
        "r2/adaptive_trust_reliability": float(adaptive_trust_reliability),
        "r2/adaptive_len_pressure": float(adaptive_len_pressure),
        "r2/adaptive_off_pressure": float(adaptive_off_pressure),
        "r2/adaptive_curv_pressure": float(adaptive_curv_pressure),
        "r2/adaptive_combined_pressure": float(adaptive_combined_pressure),
        "r2/adaptive_pressure_gate": float(adaptive_pressure_gate),
        "r2/adaptive_strength_scale": float(adaptive_strength_scale),
        "r2/geo_trust_advantage_mean": geo_trust_advantage.mean().detach().item(),
        "r2/geo_effective_progress_mean": geo_effective_progress.mean().detach().item(),
        "r2/geo_off_drift_mean": geo_off_drift.mean().detach().item(),
        "r2/geo_trust_gate_mean": geo_trust_gate.mean().detach().item(),
        "r2/rfpo_curvature_violation_mean": rfpo_curvature_violation.mean().detach().item(),
        "r2/geo_centered_mean": geo_centered.mean().detach().item(),
        "r2/geo_term_mean": geo_term.mean().detach().item(),
        "r2/geo_term_abs_mean": geo_term.abs().mean().detach().item(),
        "r2/geo_progress_mean": geo_progress.mean().detach().item(),
        "r2/geo_frontier_expansion_mean": geo_frontier_expansion.mean().detach().item(),
        "r2/geo_off_recovery_mean": geo_off_recovery.mean().detach().item(),
        "r2/geo_valid_transition_mean": geo_valid_transition.mean().detach().item(),
        "r2/adv_before_mean": _masked_mean(advantages, response_mask),
        "r2/adv_after_mean": _masked_mean(advantages_new, response_mask),
        "r2/adv_sign_flip_count": float(sign_flip),
    }
    return R2AdvantageResult(advantages=advantages_new, weights=weights, metrics=metrics)
