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

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine=0, compute_score=None, reward_fn_key="data_source", config=None, **kwargs) -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source
        self.enable_manifold_health_reward = False
        self.manifold_alpha = 0.0
        self.manifold_rank_base = 1.0
        self.config = config
        self.gsm8k_cfg = {}
        if config is not None and hasattr(config, "reward"):
            self.gsm8k_cfg = dict(config.reward.get("gsm8k", {}))
        from verl.workers.reward_manager.rfpo import RicciFrontierReward

        rfpo_cfg = config.reward.get("rfpo", {}) if config is not None and hasattr(config, "reward") else {}
        r2_cfg = config.reward.get("r2_grpo", {}) if config is not None and hasattr(config, "reward") else {}
        self.r2_grpo_enabled = bool(r2_cfg.get("enable", False))
        self.r2_reward_legacy = self.r2_grpo_enabled and r2_cfg.get("mode", "diagnostic") == "reward_legacy"
        self.rfpo_reward = RicciFrontierReward(rfpo_cfg)

    @staticmethod
    def calculate_spectral_efficiency(h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Compute effective rank from hidden states h with shape [L, D]."""
        if h.dim() != 2:
            raise ValueError(f"Expected hidden states shape [L, D], but got {tuple(h.shape)}")
        if h.size(0) <= 1:
            return torch.tensor(1.0, device=h.device, dtype=h.dtype)

        h_centered = h - h.mean(dim=0)
        cov = torch.matmul(h_centered.t(), h_centered) / max(h.size(0) - 1, 1)
        eigvals = torch.linalg.eigvalsh(cov)
        eigvals = torch.clamp(eigvals, min=eps)
        probs = eigvals / torch.clamp(eigvals.sum(), min=eps)
        spectral_entropy = -torch.sum(probs * torch.log(probs))
        return torch.exp(spectral_entropy)

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}
        task_rewards = []
        valid_response_lengths = []

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}))
            if self.gsm8k_cfg:
                extra_info["gsm8k"] = self.gsm8k_cfg
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
            extra_info["num_turns"] = num_turns
            extra_info["rollout_reward_scores"] = rollout_reward_scores

            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            if self.enable_manifold_health_reward:
                rank_eff = None
                if "rank_eff" in data_item.batch.keys():
                    rank_eff = float(data_item.batch["rank_eff"].item())
                elif "hidden_states" in data_item.batch.keys():
                    hidden_states = data_item.batch["hidden_states"]
                    if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                        hidden_states = hidden_states.squeeze(0)
                    rank_eff = self.calculate_spectral_efficiency(hidden_states.float()).item()
                
                if rank_eff is not None:
                    # SpectraLog 奖励：对数增益公式（更稳定）
                    import math
                    spectral_reward = self.manifold_alpha * math.log(rank_eff + 1.0)
                    reward = float(reward) + spectral_reward
                    reward_extra_info["rank_eff"].append(rank_eff)
                    reward_extra_info["spectral_reward"].append(spectral_reward)
                    reward_extra_info["score_base"].append(float(score) if not isinstance(score, dict) else score["score"])

            task_rewards.append(float(reward))
            valid_response_lengths.append(int(valid_response_length.item() if torch.is_tensor(valid_response_length) else valid_response_length))
            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if task_rewards:
            task_scores = torch.tensor(task_rewards, dtype=torch.float32)
            group_ids = data.non_tensor_batch.get("uid", None)
            rfpo_result = self.rfpo_reward.compute(data, task_scores=task_scores, group_ids=group_ids)
            allow_rfpo_additive = not self.r2_grpo_enabled or self.r2_reward_legacy
            for i, shaped in enumerate(rfpo_result.reward.cpu().tolist()):
                if allow_rfpo_additive and shaped != 0.0:
                    reward_tensor[i, valid_response_lengths[i] - 1] += float(shaped)
            for key, value in rfpo_result.metrics.items():
                reward_extra_info[key].extend(value.detach().cpu().tolist())
            reward_extra_info["score_base"].extend(task_scores.cpu().tolist())
            reward_extra_info["score_total"].extend(reward_tensor.sum(dim=-1).cpu().tolist())

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
