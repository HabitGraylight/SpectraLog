# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.trainer.config.config import ModuleConfig

from .rollout import RolloutConfig

__all__ = [
    "SandboxFusionConfig",
    "RewardConfig",
    "RewardModelConfig",
    "ManifoldHealthConfig",
    "RFPOConfig",
    "R2GRPOConfig",
    "R2ExplorerConfig",
    "ResponseLoggingConfig",
]

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class RewardManagerConfig(BaseConfig):
    """Configuration for reward manager.

        A reward manager defines the mechanism of computing rule-based reward and handling different reward sources.

    Args:
        source (str): Source of the reward manager. Options: ``"register"``, ``"importlib"``. Default: ``"register"``.
        name (str, optional):
            - When ``source`` is ``"register"``, the name is used in `get_reward_manager_cls(name)``.
                See ``verl/experimental/reward/reward_manager.py`` for options. Default: ``"naive"``.
            - When ``source`` is ``"importlib"``, the name is used in ``getattr(module, name)``,
                e.g., ``"DAPORewardManager"``.
        module (ModuleConfig, optional): Optional configuration for the external module defining the reward manager,
    """

    source: str = "register"
    name: str = "naive"
    module: Optional[ModuleConfig] = field(default_factory=ModuleConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.source == "register":
            from verl.experimental.reward_loop.reward_manager.registry import REWARD_MANAGER

            assert self.name in REWARD_MANAGER, (
                f"Reward manager is not registered: {self.name=} ,{REWARD_MANAGER.keys()=}"
            )
        elif self.source == "importlib":
            # NOTE: The existence is not checked since it depends on which machine the config is initialized on.
            assert self.module is not None and self.module.path is not None, (
                "When source is importlib, module.path should be set."
            )


@dataclass
class SandboxFusionConfig(BaseConfig):
    """Configuration for cloud/local sandbox fusion.

    Args:
        url (Optional[str]): Cloud/local function URL for sandbox execution.
        max_concurrent (int): Max concurrent requests allowed to sandbox.
        memory_limit_mb (int): Max memory limit for each sandbox process in MB.
    """

    url: Optional[str] = None
    max_concurrent: int = 64
    memory_limit_mb: int = 1024


@dataclass
class RewardModelConfig(BaseConfig):
    _mutable_fields = BaseConfig._mutable_fields

    enable: bool = False
    enable_resource_pool: bool = False
    n_gpus_per_node: int = 0
    nnodes: int = 0
    model_path: Optional[str] = None
    inference: RolloutConfig = field(default_factory=RolloutConfig)


@dataclass
class ManifoldHealthConfig(BaseConfig):
    """Configuration for SpectraLog Manifold Health Reward.

    Args:
        enable (bool): Whether to enable manifold-based reward shaping.
        alpha (float): Logarithmic gain coefficient for spectral reward.
            Formula: spectral_reward = alpha * log(rank_eff + 1)
            Recommended range: 0.05 to 0.2
    """

    enable: bool = False
    alpha: float = 0.0


@dataclass
class RFPOConfig(BaseConfig):
    """Configuration for Ricci Frontier Policy Optimization reward shaping."""

    enable: bool = False
    diagnostic_only: bool = True
    beta: float = 0.05
    lambda_invalid: float = 0.05
    gamma_degen: float = 0.0
    group_uncertainty_floor: float = 0.0
    max_steps: int = 12
    min_step_tokens: int = 4
    success_bank_size: int = 4096
    recent_bank_size: int = 1024
    curvature_bank_size: int = 4096
    min_success_bank_size: int = 128
    min_curvature_bank_size: int = 32
    bank_warmup_steps: int = 0
    local_bank_sample: int = 256
    recent_bank_sample: int = 128
    delimiter_texts: list[str] = field(default_factory=lambda: ["\n", ".", ";", ":", "Therefore", "Thus", "So", "Step"])
    knn_k: int = 4
    q_low: float = 0.2
    q_high: float = 0.8
    kappa_low: float = -0.5
    kappa_high: float = 0.5
    kappa_q_low: float = 0.1
    kappa_q_high: float = 0.9
    sinkhorn_iters: int = 12
    sinkhorn_epsilon: float = 0.05
    success_threshold: float = 0.5


@dataclass
class R2GRPOConfig(BaseConfig):
    """Configuration for Ricci-Regulated Exploratory GRPO."""

    enable: bool = False
    mode: str = "diagnostic"  # diagnostic | advantage_modulation | explorer_only | reward_legacy
    beta_positive: float = 0.03
    lambda_invalid: float = 0.05
    weight_min: float = 1.0
    weight_max: float = 1.05
    warmup_steps: int = 100
    use_negative_invalid_weight: bool = False
    compute_ricci: bool = True
    require_ricci_valid: bool = True
    ricci_valid_fallback: float = 1.0
    quality_gate: bool = False
    quality_min_delta: float = 0.0
    quality_min_score: float | None = None
    suppress_bad_explore: bool = False
    bad_explore_weight: float = 0.0
    penalize_bad_offmanifold: bool = False
    bad_offmanifold_weight: float = 0.0
    bad_offmanifold_score_max: float = 0.0
    bad_offmanifold_invalid_min: float = 0.5
    contrastive_ricci_enable: bool = False
    contrastive_frontier_bonus: float = 0.04
    contrastive_frontier_min: float = 0.45
    contrastive_off_lambda: float = 0.20
    contrastive_invalid_min: float = 0.35
    contrastive_score_max: float = 0.0
    contrastive_delta_max: float = -1.0e-6
    contrastive_start_step: int = 0
    contrastive_continuous_frontier: bool = False
    contrastive_length_guard: bool = False
    contrastive_clip_ratio: float = 0.98
    contrastive_length_penalty: float = 0.0
    novelty_bonus_enable: bool = False
    novelty_min_gap: float = 0.0
    novelty_bonus: float = 0.0
    novelty_ricci_min: float = 0.0
    adaptive_ricci_enable: bool = False
    adaptive_start_step: int = 0
    adaptive_ramp_steps: int = 1
    adaptive_success_threshold: float = 1.1
    adaptive_success_ramp: float = 0.1
    adaptive_final_fallback: float = 1.0
    frontier_expansion_enable: bool = False
    frontier_expansion_alpha: float = 0.0
    frontier_expansion_start_step: int = 0
    frontier_expansion_ramp_steps: int = 1
    frontier_expansion_max_abs: float = 1.0
    frontier_expansion_center_by_group: bool = True
    frontier_expansion_normalize: bool = False
    frontier_expansion_apply_to_all: bool = True
    frontier_expansion_explore_scale: float = 1.0
    frontier_trust_region_enable: bool = False
    frontier_trust_use_trust_advantage: bool = True
    frontier_trust_min_progress: float = 0.0
    frontier_trust_progress_penalty: float = 0.20
    frontier_trust_length_penalty: float = 0.10
    frontier_trust_off_drift_penalty: float = 0.20
    frontier_trust_curvature_penalty: float = 0.10
    adaptive_trust_enable: bool = False
    adaptive_trust_ema_beta: float = 0.92
    adaptive_trust_alpha_min: float = 0.08
    adaptive_trust_alpha_max: float = 0.22
    adaptive_trust_success_mid: float = 0.18
    adaptive_trust_success_width: float = 0.18
    adaptive_trust_gate_mid: float = 0.55
    adaptive_trust_gate_width: float = 0.25
    adaptive_trust_progress_mid: float = 0.10
    adaptive_trust_progress_width: float = 0.18
    adaptive_trust_target_length_clip: float = 0.25
    adaptive_trust_target_off_drift: float = 0.10
    adaptive_trust_target_curvature: float = 0.16
    adaptive_trust_pressure_width: float = 0.20
    adaptive_trust_max_pressure: float = 1.50
    adaptive_trust_pressure_gate_enable: bool = False
    adaptive_trust_pressure_gate_strength: float = 0.70
    adaptive_trust_pressure_gate_floor: float = 0.35
    adaptive_trust_len_pressure_weight: float = 0.25
    adaptive_trust_off_pressure_weight: float = 0.35
    adaptive_trust_curv_pressure_weight: float = 0.40
    gap_max: float = 2.0
    normalize_gap: bool = True
    stopgrad_weight: bool = True


@dataclass
class R2ExplorerConfig(BaseConfig):
    """Configuration for R2-GRPO exploratory behavior policy."""

    enable: bool = False
    type: str = "policy_reference_delta"
    num_normal_per_prompt: int = 6
    num_explore_per_prompt: int = 2
    gamma: float = 0.15
    temperature: float = 1.0
    top_p: float = 0.95
    kl_cap: float = 0.1
    fallback_to_policy: bool = True
    record_behavior_logprob: bool = True
    use_behavior_logprob_as_old_logprob: bool = True
    ricci_scheduler_enable: bool = False
    scheduler_ema: float = 0.8
    frontier_low: float = 0.25
    off_high: float = 0.35
    core_high: float = 0.55
    temperature_step: float = 0.08
    min_temperature: float = 0.85
    max_temperature: float = 1.25
    top_p_step: float = 0.03
    min_top_p: float = 0.90
    max_top_p: float = 1.0
    increase_explore_on_core: bool = False
    max_num_explore_per_prompt: int = 2


@dataclass
class ResponseLoggingConfig(BaseConfig):
    """Configuration for response/rank_eff logging.

    Args:
        enable (bool): Whether to enable JSONL logging for responses and rank_eff.
        path (Optional[str]): Log path. Worker pid suffix is appended automatically.
        max_records (int): Max number of records per worker. 0 means unlimited.
    """

    enable: bool = False
    path: Optional[str] = None
    max_records: int = 0


@dataclass
class RewardConfig(BaseConfig):
    _mutable_fields = BaseConfig._mutable_fields

    # reward manager args
    num_workers: int = 8
    reward_manager: RewardManagerConfig = field(default_factory=RewardManagerConfig)

    # reward model args
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)

    # sandbox fusion args
    sandbox_fusion: SandboxFusionConfig = field(default_factory=SandboxFusionConfig)

    # SpectraLog: manifold health reward args
    manifold_health: ManifoldHealthConfig = field(default_factory=ManifoldHealthConfig)

    # RFPO: Ricci frontier reward shaping args
    rfpo: RFPOConfig = field(default_factory=RFPOConfig)

    # R2-GRPO: use Ricci/gap as advantage modulation instead of additive reward
    r2_grpo: R2GRPOConfig = field(default_factory=R2GRPOConfig)

    # R2-GRPO: exploratory behavior policy settings
    explorer: R2ExplorerConfig = field(default_factory=R2ExplorerConfig)

    # SpectraLog: response and effective-rank logging args
    response_logging: ResponseLoggingConfig = field(default_factory=ResponseLoggingConfig)
