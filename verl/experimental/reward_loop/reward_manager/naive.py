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

import inspect
import json
import os

import torch

from verl import DataProto
from verl.experimental.reward_loop.reward_manager import register
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.utils.reward_score import default_compute_score


@register("naive")
class NaiveRewardManager(RewardManagerBase):
    """The reward manager."""

    def __init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        self.compute_score = compute_score or default_compute_score
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.gsm8k_cfg = dict(self.config.reward.get("gsm8k", {}))
        manifold_cfg = self.config.reward.get("manifold_health", {})
        self.enable_manifold_health_reward = manifold_cfg.get("enable", False)
        self.manifold_alpha = float(manifold_cfg.get("alpha", 0.0))
        self.manifold_rank_base = manifold_cfg.get("rank_base", 1.0)
        response_log_cfg = self.config.reward.get("response_logging", {})
        self.enable_response_logging = bool(response_log_cfg.get("enable", False))
        self.response_log_max_records = int(response_log_cfg.get("max_records", 0))
        self.response_log_count = 0
        self.response_log_path = None
        if self.enable_response_logging:
            default_base = os.path.join(self.config.trainer.default_local_dir, "response_logs", "responses_rank_eff")
            configured_base = response_log_cfg.get("path", None)
            base_path = configured_base or default_base
            root, ext = os.path.splitext(base_path)
            if ext == "":
                ext = ".jsonl"
            self.response_log_path = f"{root}_pid{os.getpid()}{ext}"
            os.makedirs(os.path.dirname(self.response_log_path), exist_ok=True)

    def _append_response_log(self, record: dict) -> None:
        if not self.enable_response_logging or self.response_log_path is None:
            return
        if self.response_log_max_records > 0 and self.response_log_count >= self.response_log_max_records:
            return
        with open(self.response_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.response_log_count += 1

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

    async def run_single(self, data: DataProto) -> dict:
        assert len(data) == 1, "Only support single data item"
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]
        prompt_ids = data_item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]
        valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
        valid_prompt_ids = prompt_ids[-valid_prompt_length:]

        data_source = data_item.non_tensor_batch["data_source"]
        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}))
        if self.gsm8k_cfg:
            extra_info["gsm8k"] = self.gsm8k_cfg
        tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
        if tool_extra_fields is not None:
            extra_info.update(tool_extra_fields.items())

        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        response_str = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        )
        prompt_str = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True))

        extra_reward_kwargs = (
            {
                "reward_router_address": self.reward_router_address,
                "reward_model_tokenizer": self.reward_model_tokenizer,
            }
            if self.reward_router_address is not None
            else {}
        )
        if self.is_async_reward_score:
            result = await self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
                **extra_reward_kwargs,
            )
        else:
            result = await self.loop.run_in_executor(
                None,
                lambda: self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                    **extra_reward_kwargs,
                ),
            )

        reward_extra_info = {}

        score: float
        if isinstance(result, dict):
            score = result["score"]
            for key, value in result.items():
                reward_extra_info[key] = value
        else:
            score = result
            reward_extra_info["acc"] = score

        reward = float(score)

        rank_eff = None
        if "rank_eff" in data_item.batch.keys():
            rank_eff = float(data_item.batch["rank_eff"].reshape(-1)[0].item())
        elif "hidden_states" in data_item.batch.keys():
            # Backward compatibility path.
            hidden_states = data_item.batch["hidden_states"]
            if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                hidden_states = hidden_states.squeeze(0)
            rank_eff = self.calculate_spectral_efficiency(hidden_states.float()).item()

        if rank_eff is not None:
            reward_extra_info["rank_eff"] = rank_eff

        if self.enable_manifold_health_reward and rank_eff is not None:
                # SpectraLog 奖励：使用对数增益（自然饱和，避免爆炸）
                # 奖励那些"逻辑宽度"更广的生成路径
                import math
                spectral_reward = self.manifold_alpha * math.log(rank_eff + 1.0)
                reward = reward + spectral_reward
                
                # 详细日志用于 wandb 监控
                reward_extra_info["spectral_reward"] = spectral_reward
                reward_extra_info["score_base"] = float(score)
                reward_extra_info["score_total"] = float(reward)

        if self.enable_response_logging:
            log_record = {
                "data_source": data_source,
                "prompt": prompt_str,
                "response": response_str,
                "ground_truth": ground_truth,
                "score_base": float(score),
                "score_total": float(reward),
                "rank_eff": reward_extra_info.get("rank_eff", None),
                "spectral_reward": reward_extra_info.get("spectral_reward", 0.0),
                "response_length": int(valid_response_length.item()) if torch.is_tensor(valid_response_length) else int(valid_response_length),
            }
            await self.loop.run_in_executor(None, lambda: self._append_response_log(log_record))

        return {"reward_score": reward, "reward_extra_info": reward_extra_info}
