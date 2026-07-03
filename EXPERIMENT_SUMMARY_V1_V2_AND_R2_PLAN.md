# SpectraLog / RFPO 实验总结与第三版 R2-GRPO 计划

> 更新时间：2026-05-24  
> 工作目录：`/root/specralog`  
> 当前分支：`ricci`  
> 已有分支：`main`、`ricci`  
> 下一步：新建第三版分支，按 `R2_GRPO_experiment_guide.md` 做 R2-GRPO。

---

## 1. 总览

我们已经完成两版方法探索：

| 版本 | 对应分支 | 方法 | 当前结论 |
|---|---|---|---|
| V1 | `main` | SpectraLog：effective rank / manifold health reward / spectral regularization | 代码思路完整，但没有形成稳定、可用的实验结论；保留为参考 |
| V2 | `ricci` | RFPO：reasoning trajectory graph + Ollivier-Ricci curvature + additive reward shaping | 代码和实验跑通，但小规模验证未优于 GRPO；clean seed 对照中明显弱于 GRPO |
| V3 | 待新建 | R2-GRPO：anti-reference explorer + gap x Ricci advantage modulation | 准备按 `R2_GRPO_experiment_guide.md` 重新设计 |

核心判断：

```text
V1 的 effective-rank 主线容易变成“表示复杂度奖励”，不一定对应有效推理探索。
V2 的 Ricci graph geometry 接入成功，但 additive reward 不稳定，更多是在惩罚/筛掉轨迹。
V3 不再把 Ricci 直接加进 reward，而是把 Ricci 作为探索轨迹的结构可信度，用来调制 advantage。
```

---

## 2. V1：SpectraLog 总结

SpectraLog 关注 hidden-state manifold health，希望在 GRPO/RLVR 中监控并改善推理轨迹的表示空间。

主要机制：

```text
1. 对 response hidden states 计算 effective rank。
2. 在 reward 端加入 manifold health reward：
   spectral_reward = alpha * log(eff_rank + 1)
   total_reward = task_reward + spectral_reward
3. 在 policy loss 端加入 spectral regularization：
   policy_loss = grpo_loss + lambda_spectral * ||H||_F
```

根据 `PROGRESS.md`，V1 主要改动包括：

| 文件 | 功能 |
|---|---|
| `verl/workers/actor/dp_actor.py` | hidden states 提取、effective rank 计算、谱正则化 |
| `verl/workers/fsdp_workers.py` | rank_eff 跨 worker 传递 |
| `verl/trainer/ppo/ray_trainer.py` | manifold reward 触发逻辑 |
| `verl/workers/reward_manager/naive.py` | 同步 reward path 的流形奖励 |
| `verl/experimental/reward_loop/reward_manager/naive.py` | 异步 reward loop 的流形奖励和 response logging |

V1 的主要问题：

```text
1. effective rank 高不等于 reasoning path 有效。
2. reward 可能鼓励 hidden-state 复杂度，而不是答案正确性。
3. 研究叙事和已有 MRPO / spectral exploration 类方向相似。
4. 早期训练记录没有形成稳定的可比结果。
```

结论：V1 保留为技术储备，不继续作为主线。

---

## 3. V2：RFPO 总结

RFPO 把每条 response 构造成 step-level reasoning trajectory graph，用 Ricci 曲率识别 valid frontier exploration。

核心结构：

```text
节点：reasoning step embeddings
时间边：同一 response 中 step_t -> step_{t+1}
邻域边：当前 step 与 success bank / recent bank 的 kNN anchors
区域：由 success graph 局部距离分布定义 core / frontier / off
曲率：在 temporal edges 上计算 Ollivier-Ricci curvature
reward：奖励 frontier 且曲率合法的探索，惩罚 off-manifold / invalid transition
```

RFPO 已在 `ricci` 分支中接入训练流程：

| 模块 | 状态 |
|---|---|
| step embedding 提取 | 完成 |
| reasoning trajectory graph construction | 完成 |
| success bank / recent bank / curvature bank | 完成 |
| core / frontier / off 检测 | 完成 |
| temporal edge Ollivier-Ricci curvature | 完成 |
| Sinkhorn W1 近似 | 完成 |
| RFPO reward 写入 reward tensor | 完成 |
| W&B 指标记录 | 完成 |
| GRPO baseline 对照 | 完成 |

关键文件：

```text
verl/workers/reward_manager/rfpo.py
verl/workers/actor/dp_actor.py
verl/workers/fsdp_workers.py
verl/trainer/ppo/ray_trainer.py
verl/workers/reward_manager/naive.py
verl/workers/config/reward.py
verl/trainer/config/reward/reward.yaml
```

主要实验设置：

```text
Model: Qwen3-0.6B cold-start SFT
Task: GSM8K
Train samples: 1024
Val samples: 128
Total steps: 384
Rollout n: 4
max_model_len: 2048
W&B project: rfpo_qwen3_0.6b_gsm8k
Output root: /root/specralog/outputs
```

核心结果：

| Run | 输出目录 | final val | best val | 备注 |
|---|---|---:|---:|---|
| GRPO prev | `outputs/grpo_baseline_long1024_e3` | `0.6328125` | `0.6328125` | 纯 GRPO baseline |
| RFPO prev | `outputs/rfpo_phase1_beta003_long1024_e3_bootstrap` | `0.625` | `0.640625` | bootstrap resume；best 略高但 final 未胜 |
| GRPO seed123 | `outputs/grpo_baseline_long1024_e3_seed123` | `0.6015625` | `0.625` | clean seed=123 baseline |
| RFPO seed123 | `outputs/rfpo_beta003_long1024_e3_seed123` | `0.5625` | `0.59375` | clean seed=123 RFPO，明显弱于 GRPO |

seed123 clean 对照：

```text
GRPO seed123:
  best  = 0.625 at step 330
  final = 0.6015625 at step 384

RFPO seed123:
  best  = 0.59375 at step 310/330
  final = 0.5625 at step 384
```

RFPO 确实接入并生效，不是没有跑起来：

```text
RFPO seed123 final:
  reward/score_base      = 0.65625
  reward/score_total     = 0.655593
  rfpo/reward            = -0.0006568
  rfpo/degen             = 0.90625
  rfpo/group_reward_gate = 0.0859375
  rfpo/bank_size         = 4096
  rfpo/curvature_bank    = 4096
```

V2 结论：

```text
1. RFPO reward 多数时候是小负项。
2. degen 比例偏高，几何信号主要在压制样本。
3. group_reward_gate 偏低，真正被 reward shaping 影响的样本有限。
4. prev run 的 RFPO best 只比 GRPO 高 1/128，属于验证集噪声范围。
5. clean seed123 中 RFPO 明显低于 GRPO。
```

因此：

```text
不要继续简单调大 beta / lambda_invalid。
不要继续把 Ricci 作为直接 reward。
不要把 success bank 变成 imitation target。
RFPO 的 graph / curvature 模块应保留为 diagnostic 或 structural validity signal。
```

---

## 4. 为什么转向 V3：R2-GRPO

V2 的问题不是 Ricci 完全没价值，而是 Ricci 放错了训练位置。

V2 写法：

```text
score_total = score_base + rfpo_reward
```

问题：

```text
1. geometry 不是 correctness proxy，不能直接定义答案好坏。
2. 小模型和小样本下，曲率噪声会污染 reward。
3. additive reward 会破坏 GRPO 原本稳定的 task learning。
```

V3 改成：

```text
score_total = score_base
```

Ricci 只调制 learning strength：

```text
如果探索样本 task reward 为正，
并且它对当前 policy 来说是低概率轨迹，
同时 Ricci graph structure 可信，
则增强它的 positive advantage。
```

一句话：

```text
Ricci 不判断答案对错，只判断探索轨迹是否结构可信、是否值得更强学习。
```

---

## 5. V3：R2-GRPO 设计

第三版按 `R2_GRPO_experiment_guide.md` 实现：

```text
R2-GRPO = Ricci-Regulated Exploratory GRPO
```

核心闭环：

```text
current policy / reference policy
        ↓
anti-reference explorer q_theta
        ↓
生成低概率探索轨迹
        ↓
task verifier 给 R_task
        ↓
Ricci graph validity 给结构可信度
        ↓
gap x Ricci 调制 GRPO advantage
        ↓
pi_theta 学习 validated exploratory trajectories
```

与 RFPO 的关键区别：

| 维度 | RFPO V2 | R2-GRPO V3 |
|---|---|---|
| Ricci 位置 | 直接加到 reward | 只调制 advantage |
| score_total | `score_base + rfpo_reward` | `score_base` |
| 探索来源 | 当前 policy rollout | normal + explorer mixed rollout |
| 学习目标 | frontier reward shaping | task-verified low-probability exploratory trajectories |
| 稳定性约束 | reward coefficient | weight clamp + no sign flip |

第一版推荐 policy-reference delta explorer：

```text
logits_q = logits_policy + gamma * stopgrad(logits_policy - logits_ref)
```

保守起步配置：

```yaml
explorer:
  enable: true
  type: policy_reference_delta
  gamma: 0.15
  num_normal_per_prompt: 6
  num_explore_per_prompt: 2
  temperature: 1.0
  top_p: 0.95
  kl_cap: 0.1
  fallback_to_policy: true
  record_behavior_logprob: true
  use_behavior_logprob_as_old_logprob: true
```

Advantage modulation：

```text
R_task_i in {0, 1}
A_task_i = normalize_group(R_task_i)
gap_i = [log q_theta(y_i | x_i) - log pi_theta(y_i | x_i)] / len(y_i)
gap_i = clip(gap_i, 0, gap_max)

if sample_type == explore and A_task_i > 0:
    A_i' = A_task_i * [1 + beta * gap_i * ricci_valid_i]
else:
    A_i' = A_task_i
```

关键约束：

```text
1. Ricci 不改变 advantage 符号。
2. weight clamp 到 [1.0, 1.05] 或 [1.0, 1.10]。
3. score_total 始终等于 score_base。
4. explore 样本 PPO ratio 必须使用 behavior_logprob = log q_theta。
```

推荐起步配置：

```yaml
r2_grpo:
  enable: true
  mode: advantage_modulation
  beta_positive: 0.03
  weight_min: 1.0
  weight_max: 1.05
  warmup_steps: 100
  use_negative_invalid_weight: false
  gap_max: 2.0
  normalize_gap: true
  stopgrad_weight: true
```

---

## 6. V3 实现 checklist

建议新建第三版分支：

```bash
git checkout main
git checkout -b r2-grpo
```

第一阶段代码目标：

```text
1. 新增 explorer 配置。
2. 新增 r2_explorer.py，封装 logits_q、top-p mask、KL cap、fallback。
3. rollout 支持 normal + explore 混合采样。
4. explore 样本记录 behavior_log_probs = log q_theta。
5. batch 中记录 sample_type、behavior_log_probs、exploration_gap。
6. RFPO/Ricci 模块改成 diagnostic 输出，不再改 reward。
7. 新增 r2_advantage.py，封装 advantage modulation。
8. 在 GRPO advantage 计算后应用 R2 weight。
9. 检查 adv_sign_flip_count 必须为 0。
10. 增加 W&B 日志。
```

重点文件：

```text
verl/workers/actor/dp_actor.py
verl/workers/fsdp_workers.py
verl/trainer/ppo/ray_trainer.py
verl/workers/reward_manager/naive.py
verl/experimental/reward_loop/reward_manager/naive.py
verl/utils/r2_explorer.py
verl/utils/r2_advantage.py
verl/workers/reward_manager/rfpo.py 或拆出 rfpo_curvature.py
```

---

## 7. V3 最小实验矩阵

继续使用当前小规模设置：

```text
Qwen3-0.6B
GSM8K
train_max_samples = 1024
val_max_samples = 128
total_steps = 384
W&B enabled
outputs under /root/specralog/outputs
```

Stage 0：

| Run | 目的 |
|---|---|
| GRPO seed123 | baseline，可先复用已有结果 |
| R2 diagnostic-only | explorer 和 Ricci 指标接入，但不改 reward / advantage |

验收：

```text
sample_type 字段正确
explore 数量正确
behavior_log_probs 非空
gap_explore > gap_normal
score_total = score_base
adv_sign_flip_count = 0
val 不明显低于 GRPO
```

Stage 1：

| Run | 目的 |
|---|---|
| GRPO | baseline |
| GRPO + high-temp explorer only | 排除 naive sampling |
| GRPO + policy-reference explorer only | 测 explorer proposal 价值 |

Stage 2：

| Run | 目的 |
|---|---|
| explorer only | 对照 |
| explorer + gap advantage weighting | 测低概率正确轨迹是否值得加强 |

Stage 3：

| Run | 目的 |
|---|---|
| explorer + gap | 对照 |
| explorer + gap x ricci_valid | 主方法 |
| explorer + gap x random_weight | 排除随机 reweight 效应 |

---

## 8. 必须记录的 W&B 指标

```text
explorer/enabled
explorer/gamma
explorer/num_normal
explorer/num_explore
explorer/kl_q_pi_mean
explorer/kl_q_pi_max
explorer/fallback_rate
explorer/gap_mean
explorer/gap_std
explorer/gap_pos_mean

reward/score_base
reward/score_total
reward/pass_rate_group
reward/pass_rate_normal
reward/pass_rate_explore

r2/weight_mean
r2/weight_std
r2/weight_explore_pos_mean
r2/adv_before_mean
r2/adv_after_mean
r2/adv_sign_flip_count

rfpo/ricci_valid_mean
rfpo/ricci_invalid_mean
rfpo/degen_mean
rfpo/frontier_score_mean
rfpo/curvature_violation_mean
rfpo/ricci_valid_explore_correct
rfpo/ricci_valid_explore_wrong

ppo/ratio_normal_mean
ppo/ratio_explore_mean
ppo/ratio_explore_std
ppo/ratio_explore_clip_frac
```

---

## 9. 成功和停止标准

最低成功标准：

```text
R2-GRPO final/best val 不应低于 GRPO 超过 1-2 个样本误差。
128-val 设置下，1 sample = 0.0078125。
```

有效探索证据：

```text
gap_explore > gap_normal
explore correct 样本非零
correct explore 的 ricci_valid 高于 wrong explore
R2 权重主要加强 positive-adv explore 样本
adv_sign_flip_count = 0
```

Ricci 有价值的证据：

```text
explorer + gap x ricci
优于或稳定于
explorer + gap
和
explorer + gap x random_weight
```

停止条件：

```text
pass_rate_explore 接近 0
ratio_explore_clip_frac 很高
gap_explore 不高于 gap_normal
r2/weight_mean 长期接近 1
val 明显低于 GRPO
```

---

## 10. 交接结论

当前最重要的结论：

```text
V2 的 RFPO additive reward 已经被小规模实验基本否定。
Ricci geometry 本身不要丢，但应降级为 structural validity / diagnostic signal。
第三版应该围绕“探索样本生成 + task 验证 + Ricci 调制 advantage”重新组织。
```

下一步：

```text
1. 从 `main` 或干净基线开新分支。
2. 不继承 RFPO additive reward 的训练逻辑。
3. 复用 RFPO 的 step graph / curvature diagnostic 代码。
4. 优先实现 diagnostic-only R2，确认 explorer/gap/behavior_logprob 正确。
5. 再依次跑 explorer-only、gap weighting、gap x Ricci weighting。
```

第三版要回答的核心问题：

```text
explorer 是否真的产生有价值的低概率样本？
gap 是否能识别当前 policy 难以自然生成的正确轨迹？
Ricci 是否能过滤结构无效探索？
advantage modulation 是否比 additive reward 更稳？
```
---

## 11. V3 / RRE 当前小实验记录（2026-05-25）

在 `RRE` 分支上完成了 R2-GRPO 第三版的稳定性排查和小型对照。关键发现是：早期 val 长期为 0 的主要原因不是模型完全不会做 GSM8K，而是默认 GSM8K scorer 只接受 `#### number` strict 格式；response log 中有答对但未带 `####` 的样本。已增加 `reward.gsm8k.method=flexible` 配置入口。

小型 64-sample 对照：

| Run | 输出目录 | W&B | final val acc | 结论 |
|---|---|---|---:|---|
| R2 gap-only flexible | `outputs/r2_gaponly_flexible_small64_seed123` | `76z3y4v6` | `0.359375` | reward/advantage/R2 weight 链路恢复，`r2/weight_explore_pos_mean` 在部分 step > 1 |
| GRPO flexible baseline | `outputs/grpo_flexible_small64_seed123` | `liczt4zu` | `0.375` | 同 scorer 下略高于 R2，且生成更短、速度更快 |

阶段结论：

```text
1. strict scorer 会造成假性 reward=0；后续 GSM8K 对照必须明确 strict/flexible。
2. gap-only R2 证明链路可用，但没有超过 GRPO。
3. 高温 explore 的成本和方差较高，不能无条件加权。
4. 下一版改成 R2-Select：只在同 prompt 下 explore task score 明确超过 normal 时增强；explore 没赢时保持 GRPO 或抑制 explore advantage。
```

---

## 12. R2-Select 256-step 对照记录（2026-05-25）

为了避免 64-sample 小实验过短导致误判，在同一 `RRE` 分支上把训练规模扩大到 `train_max_samples=256`，对应 `64` 个训练 step，验证集固定 `128` 条。

| Run | 输出目录 | W&B | val acc 轨迹 | final / best | 结论 |
|---|---|---|---|---:|---|
| R2-Select flexible 256 | `outputs/r2_select_flexible_256_seed123` | `mc7ivzw8` | step16 `0.3828125`, step32 `0.34375`, step64 `0.3515625` | `0.3515625` / `0.3828125` | 硬筛选过于保守，很多 step 将 explore 样本压到低权重，实际 batch 信号变少 |
| GRPO flexible 256 | `outputs/grpo_flexible_256_seed123` | `ooxop91g` | step16 `0.390625`, step32 `0.390625`, step48 `0.3828125`, step64 `0.3828125` | `0.3828125` / `0.390625` | 同等训练规模下更稳，仍是当前强基线 |

R2-Select 关键诊断：

```text
r2_select/explore_win_rate 在少数 step 非零，但 final 附近回到 0。
r2_select/quality_delta_explore_mean 多数为负。
r2/bad_explore_ratio 可到 1.0，说明硬 suppression 常常把 explore 半边样本变成低效样本。
```

阶段判断：

```text
GRPO 难超越不是偶然。当前任务 reward 已经很干净，GRPO 的两个 normal rollout 样本效率高；
R2 如果用高温 explore 替换 normal rollout，就必须保证 explore_win_rate 足够高，否则等价于用更噪的样本占掉稳定样本。
```

下一版采用更稳定的 soft-gate 方案：

```text
1. 训练步数继续放大到 128 step（train_max_samples=512）。
2. 降低 explore 温度，避免过长/跑偏样本。
3. 不再将 bad explore 直接清零，改用 soft weight，保留一定学习信号。
4. beta_positive 降低，先追求不伤 GRPO，再观察是否有长期收益。
```

---

## 13. R2 soft-gate 512 / 128-step 结果（2026-05-25）

本轮在 `RRE` 分支继续扩大训练规模，并将 R2-Select 的 hard suppression 改为 soft-gate：

```text
train_max_samples=512
train_batch_size=4
total_steps=128
val_max_samples=128
explorer_temperature=1.05
quality_gate=true
quality_min_delta=-0.001
bad_explore_weight=0.25
weight_min=0.25
weight_max=1.10
beta_positive=0.04
```

结果：

| Run | 输出目录 | W&B | val acc 轨迹 | final / best | 结论 |
|---|---|---|---|---:|---|
| R2 soft-gate flexible 512 | `outputs/r2_softgate_flexible_512_seed123` | `wuirqjkp` | step32 `0.3984375`, step64 `0.3515625`, step96 `0.40625`, step128 `0.3984375` | `0.3984375` / `0.40625` | 当前 R2 系列最好结果，首次超过 GRPO-256 的 best `0.390625` |

关键诊断：

```text
step128 r2_select/explore_win_rate = 0.5
step128 r2_select/quality_delta_explore_mean = 0.5
step128 r2/quality_ok_ratio = 1.0
step128 r2/bad_explore_ratio = 0.0
step128 ppo/ratio_explore_clip_frac = 0.063
```

阶段判断：

```text
soft-gate 比 hard suppression 稳定。它不再把 bad explore 完全清零，避免有效 batch 过小；
降低 explore 温度后，explore 样本质量也有改善。当前结果不是大幅胜出，但已经从“明显不如 GRPO”变成“略高于 GRPO-256 best”。
```

后续建议：

```text
1. 需要跑同等 512/128-step 的 GRPO baseline，公平确认 soft-gate 是否真有增益。
2. 如果 GRPO-512 仍低于 0.40625，可以再跑 2-3 个 seed 做小规模显著性确认。
3. 如果 GRPO-512 追平或超过 soft-gate，则说明本轮提升主要来自训练更长，而不是 R2 机制。
```

---

## 14. GRPO 512 / 128-step 强 baseline（2026-05-25）

为公平对比 R2 soft-gate，本轮补跑同规模纯 GRPO：

```text
train_max_samples=512
train_batch_size=4
total_steps=128
val_max_samples=128
reward.gsm8k.method=flexible
reward.r2_grpo.enable=false
reward.explorer.enable=false
```

结果：

| Run | 输出目录 | W&B | val acc 轨迹 | final / best | 结论 |
|---|---|---|---|---:|---|
| GRPO flexible 512 | `outputs/grpo_flexible_512_seed123` | `sjcakmwm` | step32 `0.3984375`, step64 `0.3984375`, step96 `0.390625`, step128 `0.40625` | `0.40625` / `0.40625` | 同规模下追平并略高于 R2 soft-gate final |

与 R2 soft-gate 512 对比：

| Method | final | best |
|---|---:|---:|
| R2 soft-gate flexible 512 | `0.3984375` | `0.40625` |
| GRPO flexible 512 | `0.40625` | `0.40625` |

阶段判断：

```text
R2 soft-gate 的 0.40625 best 不能证明机制胜出；同规模 GRPO 也达到 0.40625，并且 final 更高。
当前 R2 机制更像是没有明显伤害 GRPO，但尚未提供稳定增益。
```

下一步如果继续 R2，应改变问题设定：

```text
1. 不再用 1 normal + 1 explore 替代 GRPO 的采样结构；
2. 改为 2 normal + 1 explore，把 explore 作为额外候选/diagnostic/selector；
3. 或者只保留 R2 诊断指标，不直接改 advantage，先证明 explore_win_rate 可重复高于 baseline。
```

---

## 15. R2-Extra 方案实现与启动（2026-05-27）

基于前面 R2 soft-gate 与同规模 GRPO-512 的对比，新的实现不再用 explore 替代 GRPO 的正常采样，而是保留 GRPO 主干并增加额外探索：

```text
rollout.n = 3
num_normal_per_prompt = 2
num_explore_per_prompt = 1
```

核心改动：

```text
1. 新增 `run_r2_extra_sglang_safe.sh`，默认使用 2 normal + 1 explore。
2. `annotate_r2_quality_delta` 额外写入 `r2_task_score`。
3. `apply_r2_advantage_weight` 支持 `quality_min_score`。
4. bad explore 可被完全 suppress，normal rollouts 保持 GRPO 主干训练信号。
5. 新增诊断指标：
   - r2/quality_ok_explore_ratio
   - r2/task_score_explore_mean
   - r2/suppressed_explore_ratio
   - r2_select/task_score_explore_mean
   - r2_select/task_score_normal_mean
```

本轮启动实验：

| Run | tmux | 输出目录 | W&B | 配置 |
|---|---|---|---|---|
| R2-Extra flexible 512 | `r2_extra_512` | `outputs/r2_extra_flexible_512_seed123` | `qwpauiuc` | 512 train samples, 128 steps, 128 val samples |

启动早期确认：

```text
explorer/num_normal = 2
explorer/num_explore = 1
explorer/explore_ratio ≈ 0.333
quality_min_score = 1.0
bad explore 会被 suppress 到 0 权重
```

目标：

```text
对比 GRPO-512 final/best = 0.40625 / 0.40625。
如果 R2-Extra final >= 0.4140625 或 best >= 0.421875，才认为有初步有效增益。
```

---

## 16. R2-Extra 512 / 128-step 结果（2026-05-27）

R2-Extra 完成首轮同规模验证。该版本保留 GRPO 的两个 normal rollout，并额外增加一个 gated explore rollout：

```text
rollout.n = 3
num_normal_per_prompt = 2
num_explore_per_prompt = 1
quality_min_score = 1.0
bad explore weight = 0.0
```

结果：

| Run | 输出目录 | W&B | val acc 轨迹 | final / best | 结论 |
|---|---|---|---|---:|---|
| R2-Extra flexible 512 | `outputs/r2_extra_flexible_512_seed123` | `qwpauiuc` | step32 `0.4140625`, step64 `0.421875`, step96 `0.4375`, step128 `0.4375` | `0.4375` / `0.4375` | 当前最好结果，首次清晰超过同规模 GRPO-512 |

与强 baseline 对比：

| Method | final | best |
|---|---:|---:|
| GRPO flexible 512 | `0.40625` | `0.40625` |
| R2 soft-gate flexible 512 | `0.3984375` | `0.40625` |
| R2-Extra flexible 512 | `0.4375` | `0.4375` |

提升幅度：

```text
R2-Extra final 比 GRPO-512 final 高 0.03125。
在 val_max_samples=128 下，相当于多答对 4 个样本。
```

关键诊断：

```text
explorer/num_normal = 2
explorer/num_explore = 1
explorer/explore_ratio ≈ 0.333
step128 r2/quality_ok_explore_ratio = 0.25
step128 r2/suppressed_explore_ratio = 0.75
step128 ppo/ratio_explore_clip_frac = 0.034
```

阶段判断：

```text
这次结果支持核心假设：R2 更适合作为 GRPO 之外的额外探索通道，而不是替换 GRPO 的 normal rollout。
即使大部分 explore 被 suppress，只要少量正确且不差于 normal 的 explore 被保留，就能提供额外有效信号。
```

下一步：

```text
1. 再跑至少 2 个 seed，确认不是 seed-123 偶然。
2. 可以尝试降低成本版本：每 N step 才加 explore，或只对 hard prompts 加 explore。
3. 暂时不要重新引入 hard Ricci gate；Ricci 继续作为 diagnostic/tie-breaker。
```

