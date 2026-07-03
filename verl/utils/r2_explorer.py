# Copyright 2026 R2-GRPO contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ExplorerLogitsResult:
    logits: torch.Tensor
    kl_q_pi: torch.Tensor
    fallback_mask: torch.Tensor


def _top_p_mask(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return torch.ones_like(logits, dtype=torch.bool)
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumprobs = probs.cumsum(dim=-1)
    sorted_keep = cumprobs <= top_p
    sorted_keep[..., 0] = True
    keep = torch.zeros_like(sorted_keep)
    keep.scatter_(dim=-1, index=sorted_idx, src=sorted_keep)
    return keep


def _categorical_kl(logits_q: torch.Tensor, logits_pi: torch.Tensor) -> torch.Tensor:
    log_q = torch.log_softmax(logits_q, dim=-1)
    log_pi = torch.log_softmax(logits_pi, dim=-1)
    q = log_q.exp()
    return (q * (log_q - log_pi)).sum(dim=-1)


def build_explorer_logits(
    logits_policy: torch.Tensor,
    logits_ref: torch.Tensor,
    gamma: float,
    mode: str = "policy_reference_delta",
    top_p: float = 0.95,
    kl_cap: float = 0.2,
    temperature: float = 1.0,
    fallback_to_policy: bool = True,
) -> ExplorerLogitsResult:
    """Build constrained explorer logits for R2-GRPO.

    The explorer only reweights tokens inside the policy top-p support. If the
    resulting q-policy is too far from pi, it can fall back to policy logits.
    """

    if logits_policy.shape != logits_ref.shape:
        raise ValueError(f"policy/ref logits shape mismatch: {logits_policy.shape} vs {logits_ref.shape}")

    if mode == "policy_reference_delta":
        logits_q = logits_policy + gamma * (logits_policy - logits_ref).detach()
    elif mode == "anti_reference":
        logits_q = logits_policy - gamma * logits_ref.detach()
    elif mode == "high_temp_baseline":
        logits_q = logits_policy
    else:
        raise ValueError(f"Unknown explorer mode: {mode}")

    keep = _top_p_mask(logits_policy, top_p=top_p)
    logits_q = logits_q.masked_fill(~keep, torch.finfo(logits_q.dtype).min)
    logits_q = logits_q / max(float(temperature), 1e-6)

    kl_q_pi = _categorical_kl(logits_q.float(), logits_policy.float())
    fallback_mask = torch.isfinite(kl_q_pi) & (kl_q_pi > float(kl_cap))
    if fallback_to_policy and fallback_mask.any():
        logits_q = torch.where(fallback_mask.unsqueeze(-1), logits_policy, logits_q)
        kl_q_pi = torch.where(fallback_mask, torch.zeros_like(kl_q_pi), kl_q_pi)

    return ExplorerLogitsResult(logits=logits_q, kl_q_pi=kl_q_pi, fallback_mask=fallback_mask.float())
