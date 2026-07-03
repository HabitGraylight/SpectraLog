# R2-GRPO 实验指导文档：Ricci-Regulated Exploratory GRPO

> 目标读者：代码助手 / 实验 agent  
> 目标框架：基于现有 `verl` + GRPO + Qwen3-0.6B + GSM8K  
> 当前背景：原 RFPO additive reward 已经可运行，但在 0.6B / 1024-sample 设置下未优于 GRPO。下一版不再把 Ricci 作为直接 reward，而是改成 **探索轨迹生成 + Ricci 奖励强度约束 / advantage 调制**。

---

## 0. 一句话目标

实现一个更闭环的探索式 RLVR 方法：

> 使用 **anti-reference explorer** 主动生成当前模型难以自然生成的低概率推理轨迹；使用 task reward 判断轨迹是否有用；使用 Ricci 图几何判断探索轨迹结构是否可信；最终用 `gap × ricci_validity` 调制 GRPO advantage，让模型更强地学习“正确且结构合理的低概率探索轨迹”。

方法暂名：

```text
R2-GRPO = Ricci-Regulated Exploratory GRPO
```

---

## 1. 为什么要改掉当前 RFPO additive reward

当前 RFPO reward shaping 结果：

```text
GRPO prev       final 0.6328, best 0.6328
RFPO prev       final 0.6250, best 0.6406

GRPO seed123    final 0.6016, best 0.6250
RFPO seed123    final 0.5625, best 0.5938
```

RFPO 已经接入训练，但效果不理想：

```text
reward/score_base       = 0.65625
reward/score_total      = 0.65559
rfpo/reward             = -0.000656
rfpo/degen              = 0.90625
rfpo/group_reward_gate  = 0.0859
```

这说明当前几何项主要在“惩罚/筛掉”轨迹，而不是提供有效探索方向。

### 关键判断

不要继续简单调大 `rfpo/reward` 系数。  
Ricci / graph geometry 不应该直接决定答案好坏，它更适合作为：

```text
1. 探索轨迹的结构可信度约束
2. 正向 task advantage 的学习强度调节器
3. 负向 task advantage 的无效探索压制器
```

---

## 2. 新方法的核心动机

### 2.1 问题

在 RLVR 中，reward 只能优化当前 policy 能采样到的轨迹。

如果当前模型很少访问某些低概率但潜在有用的推理路径，那么即使 reward 设计正确，模型也可能永远看不到这些轨迹。

普通 GRPO 的采样主要来自当前 policy：

```text
y ~ πθ(y | x)
```

这会导致探索被限制在模型原本的高概率输出流形附近。

### 2.2 新思路

引入一个 behavior / explorer policy：

```text
y ~ qθ(y | x)
```

其中 `qθ` 不用于最终部署，只用于生成探索样本。它的目标是产生当前 policy 难以自然生成、但仍然可读且可验证的 reasoning trajectories。

然后：

```text
task reward 判断是否正确
Ricci graph geometry 判断是否结构可信
exploration gap 衡量该轨迹对 πθ 来说有多“难自然生成”
GRPO advantage 使用 gap × Ricci 进行强度调制
```

核心闭环：

```text
current policy / reference policy
        ↓
anti-reference explorer qθ
        ↓
生成低概率探索轨迹
        ↓
task verifier 给 R_task
        ↓
Ricci graph validity 给结构可信度
        ↓
gap × Ricci 调制 GRPO advantage
        ↓
πθ 学习 validated exploratory trajectories
```

---

## 3. 和 imitation 的区别

不要奖励当前 rollout 靠近已有正确轨迹。  
不要使用 `similarity_to_success_trajectory` 作为 reward。  
不要把 success bank 当成 supervised target。

本方法强化的是：

```text
由 explorer 生成的低概率轨迹
+ 被 task reward 验证为有用
+ Ricci graph structure 没有明显断裂
```

也就是说：

```text
不是 imitation known-success trajectories
而是 reinforce task-verified low-probability exploratory trajectories
```

Ricci 只调节学习强度，不定义任务正确性。

---

## 4. 新方法总公式

### 4.1 Task reward

保留原 GRPO task reward：

```text
R_task_i ∈ {0, 1}
```

例如 GSM8K answer verifier。

### 4.2 GRPO advantage

保持原始 GRPO group normalization：

```text
A_task_i = normalize_group(R_task_i)
```

### 4.3 Exploration gap

对于 explore 样本，记录生成该 trajectory 的 behavior policy logprob：

```text
log qθ(y_i | x_i)
```

同时计算当前 policy logprob：

```text
log πθ(y_i | x_i)
```

定义长度归一化 gap：

```text
gap_i = [log qθ(y_i | x_i) - log πθ(y_i | x_i)] / len(y_i)
```

然后：

```text
gap_i = clip(gap_i, 0, gap_max)
```

解释：

- `gap_i > 0`：这条样本更像是 explorer 才容易生成的，当前 policy 自然生成概率低；
- `gap_i ≈ 0`：这条样本对当前 policy 来说不算新探索。

对于 normal rollout：

```text
gap_i = 0
```

### 4.4 Ricci validity

对每条 response 构造 step-level reasoning trajectory graph，并计算 Ricci validity：

```text
ricci_valid_i ∈ [0, 1]
ricci_invalid_i ∈ [0, 1]
```

建议第一版复用当前 RFPO 的曲率模块，但不要把它加到 reward，只输出：

```text
rfpo/ricci_valid
rfpo/ricci_invalid
rfpo/degen
rfpo/frontier_score
```

### 4.5 Advantage 调制

不要改 `score_total`。

最终只改 advantage：

```text
if A_task_i > 0:
    A_i' = A_task_i × [1 + β × gap_i × ricci_valid_i]
else:
    A_i' = A_task_i × [1 + λ × ricci_invalid_i]
```

并进行 clamp：

```text
positive_weight ∈ [1.0, 1.2]
negative_weight ∈ [1.0, 1.2]
```

第一版建议更保守：

```text
weight ∈ [1.0, 1.1]
```

### 4.6 重要约束

Ricci 不允许改变 advantage 符号。

```text
sign(A_i') = sign(A_task_i)
```

这保证 geometry 不会把错误样本变成正样本。

---

## 5. Anti-reference explorer 设计

### 5.1 为什么不是简单 high-temperature sampling

只提高 temperature 或多采样几个 sample 太 naive，因为它只是让分布更散，不知道往哪个方向探索。

我们需要一个定向远离 reference/SFT 高概率模式的 explorer。

### 5.2 Explorer policy

有两个可选版本。

#### 版本 A：policy-reference 差分型，推荐第一版

```text
logits_q = logits_policy + γ × stopgrad(logits_policy - logits_ref)
```

直觉：

- 如果某个 token 当前 policy 比 reference 更偏好，则进一步增强；
- 如果某个 token 主要来自 reference 惯性，则相对降低；
- 这是“沿 current policy 已经开始偏离 reference 的方向继续探索”。

优点：

- 比 `logits_policy - γ logits_ref` 稳；
- 不会完全选择 reference 极低概率的垃圾 token；
- 仍然保持在 current policy plausible region 附近。

#### 版本 B：anti-reference 型，后续可试

```text
logits_q = logits_policy - γ × logits_ref
```

这个更激进，可能更容易跑飞。  
需要强 top-p mask 和 KL cap。

### 5.3 必须加的约束

无论使用版本 A 还是 B，都必须限制 explorer：

```text
1. top_p mask：只在 policy top-p candidate set 内重排
2. temperature cap：temperature 不要太高
3. KL cap：q 和 π 的 token-level KL 不能过大
4. fallback：如果 q 太离谱，回退到 π 采样
```

推荐第一版：

```yaml
explorer:
  enable: true
  type: policy_reference_delta
  gamma: 0.3
  temperature: 1.0
  top_p: 0.95
  kl_cap: 0.2
  num_explore_per_prompt: 4
```

如果不稳定：

```yaml
gamma: 0.1
kl_cap: 0.1
num_explore_per_prompt: 2
```

---

## 6. Rollout 结构

原 GRPO 对每个 prompt 采样 `G` 条 response。  
新版本拆成：

```text
G = G_normal + G_explore
```

例如：

```yaml
rollout:
  n: 8

explorer:
  num_normal_per_prompt: 4
  num_explore_per_prompt: 4
```

其中：

```text
normal:  y ~ πθ
explore: y ~ qθ
```

每条样本需要记录：

```text
sample_type: normal / explore
behavior_log_probs:
  normal  = old policy logprobs
  explore = qθ logprobs
policy_log_probs:
  当前 πθ 对该样本的 logprobs
exploration_gap:
  normal  = 0
  explore = normalized(logq - logpi)
```

---

## 7. Off-policy correction

explore 样本来自 `qθ`，不是 `πθ`，因此需要处理 behavior policy logprob。

### 推荐实现

生成 explore trajectory 时记录：

```text
old_log_probs = log qθ(y_t | x, y_<t)
```

PPO/GRPO ratio 使用：

```text
ratio = exp(log πθ_new - old_log_probs)
```

也就是对于 normal 和 explore：

```text
normal old_log_probs  = log πθ_old
explore old_log_probs = log qθ_old
```

这样统一进入现有 PPO/GRPO loss。

### 重要

不要在 explore 样本上错误使用 `πθ_old` 的 logprob 作为 old_log_probs，否则 ratio 会偏。

### 额外稳定项

对 explore 样本可以使用更小的 clip range：

```yaml
explorer:
  explore_clip_ratio: 0.1
normal_clip_ratio: 0.2
```

第一版可以先不单独改 clip range，但需要记录 explore ratio 分布：

```text
explorer/ratio_mean
explorer/ratio_std
explorer/ratio_clip_frac
```

---

## 8. Ricci 模块在新方法中的角色

### 8.1 不再直接加到 reward

禁用：

```text
score_total = score_base + rfpo_reward
```

改成：

```text
score_total = score_base
```

但保留 RFPO/Ricci 指标：

```text
batch["ricci_valid"]
batch["ricci_invalid"]
batch["degen"]
batch["frontier_score"]
```

### 8.2 用 Ricci 调制 positive exploratory sample

只对正 advantage 的 explore 样本加强：

```text
if sample_type == explore and A_task > 0:
    weight = 1 + β × gap × ricci_valid
```

### 8.3 用 invalid signal 压制坏样本

对负 advantage 样本：

```text
if A_task < 0:
    weight = 1 + λ × ricci_invalid
```

但第一版可以只做 positive 部分，避免过强惩罚：

```yaml
r2_grpo:
  use_negative_invalid_weight: false
```

---

## 9. 需要修改的文件

下面文件名按现有 SpectraLog / verl 改动习惯推测，agent 需要根据实际仓库结构确认。

### 9.1 `verl/workers/actor/dp_actor.py`

#### 修改目标

支持 explorer rollout 时同时拿到：

```text
policy logits
reference logits
behavior q logits
behavior log_probs
sample_type
```

#### 需要做的事

1. 在 rollout generation 路径中加入 explorer mode。
2. normal 样本保持原生成逻辑。
3. explore 样本：
   - 前向 current policy 得到 `logits_policy`;
   - 前向 reference model 得到 `logits_ref`;
   - 构造 `logits_q`;
   - 使用 `logits_q` 采样 token;
   - 记录每个生成 token 的 `log qθ`;
   - 保存为 `old_log_probs` 或单独字段 `behavior_log_probs`;
   - 标记 `sample_type=explore`。
4. 如果已有 reference model logits 获取接口，复用；没有则需要加载 frozen reference 或调用 ref worker。

#### 原因

explore 样本来自 behavior policy `qθ`，后续 PPO ratio 必须使用 `log qθ` 作为 old logprob。

---

### 9.2 `verl/workers/fsdp_workers.py`

#### 修改目标

跨 worker / Ray 传递新增字段。

需要在 batch 中传递：

```text
sample_type
behavior_log_probs
exploration_gap
explorer_kl
ricci_valid
ricci_invalid
advantage_weight
```

#### 原因

R2-GRPO 的关键字段需要从 rollout 端传到 trainer / loss 端。

---

### 9.3 `verl/trainer/ppo/ray_trainer.py`

#### 修改目标

在 reward 计算后、advantage 计算后加入 R2-GRPO advantage modulation。

#### 需要做的事

1. 保持：

```text
score_total = score_base
```

2. 原始 GRPO advantage 计算完后：

```python
A_task = batch["advantages"]
```

3. 计算或读取：

```python
gap = batch["exploration_gap"]
ricci_valid = batch["ricci_valid"]
ricci_invalid = batch["ricci_invalid"]
sample_type = batch["sample_type"]
```

4. 计算 advantage weight：

```python
w = ones_like(A_task)

pos = A_task > 0
neg = A_task < 0
explore = sample_type == EXPLORE

w[pos & explore] = 1 + beta * gap * ricci_valid

if use_negative_invalid_weight:
    w[neg] = 1 + lambda_invalid * ricci_invalid

w = clamp(w, min=1.0, max=weight_max)
A_new = A_task * stopgrad(w)
```

5. 写回：

```python
batch["advantages"] = A_new
batch["r2/advantage_weight"] = w
```

#### 原因

Ricci 和 exploration gap 不作为 reward，而是只调制 task advantage 的学习强度。

---

### 9.4 `verl/workers/reward_manager/naive.py`

#### 修改目标

不再把 RFPO/Ricci 直接加入 total reward。

#### 需要做的事

1. 保留 task reward：

```text
score_base
score_total = score_base
```

2. 调用现有 RFPO/Ricci scoring 模块，输出 diagnostic：

```text
ricci_valid
ricci_invalid
degen
frontier_score
curvature_mean
curvature_violation
```

3. 不修改 `score_total`，除非显式设置：

```yaml
r2_grpo.mode: reward_legacy
```

#### 原因

避免 noisy geometry score 污染 reward。

---

### 9.5 `verl/experimental/reward_loop/reward_manager/naive.py`

如果使用异步 reward loop，也需要和上面同步修改。

---

### 9.6 `verl/utils/r2_explorer.py`，建议新增

#### 功能

封装 explorer logits 构造和采样逻辑。

建议函数：

```python
def build_explorer_logits(
    logits_policy,
    logits_ref,
    gamma: float,
    mode: str = "policy_reference_delta",
    top_p: float = 0.95,
    kl_cap: float = 0.2,
):
    ...
```

支持：

```text
policy_reference_delta:
    logits_q = logits_policy + gamma * stopgrad(logits_policy - logits_ref)

anti_reference:
    logits_q = logits_policy - gamma * logits_ref
```

输出：

```text
logits_q
token_kl_q_pi
fallback_mask
```

---

### 9.7 `verl/utils/r2_advantage.py`，建议新增

#### 功能

封装 advantage modulation。

建议函数：

```python
def apply_r2_advantage_weight(
    advantages,
    sample_type,
    exploration_gap,
    ricci_valid,
    ricci_invalid,
    cfg,
):
    ...
```

输出：

```text
advantages_new
weights
```

---

### 9.8 `verl/utils/rfpo_curvature.py`

复用现有 RFPO 曲率模块，但调整输出。

需要明确输出：

```text
ricci_valid: float in [0, 1]
ricci_invalid: float in [0, 1]
degen: float in [0, 1]
frontier_score: float
```

不要返回一个直接 reward scalar 作为训练主信号。

---

## 10. 配置建议

新增配置块：

```yaml
r2_grpo:
  enable: true
  mode: advantage_modulation  # diagnostic | advantage_modulation | explorer_only | reward_legacy

  beta_positive: 0.05
  lambda_invalid: 0.05
  weight_min: 1.0
  weight_max: 1.10

  warmup_steps: 100
  use_negative_invalid_weight: false

  gap_max: 2.0
  normalize_gap: true
  stopgrad_weight: true

explorer:
  enable: true
  type: policy_reference_delta  # policy_reference_delta | anti_reference | high_temp_baseline

  num_normal_per_prompt: 4
  num_explore_per_prompt: 4

  gamma: 0.3
  temperature: 1.0
  top_p: 0.95
  kl_cap: 0.2

  fallback_to_policy: true
  record_behavior_logprob: true
  use_behavior_logprob_as_old_logprob: true
```

保守起步配置：

```yaml
r2_grpo:
  beta_positive: 0.03
  weight_max: 1.05
  warmup_steps: 100
  use_negative_invalid_weight: false

explorer:
  gamma: 0.15
  num_explore_per_prompt: 2
  num_normal_per_prompt: 6
  kl_cap: 0.1
```

---

## 11. 必须记录的日志

### 11.1 Explorer 相关

```text
explorer/enabled
explorer/gamma
explorer/num_normal
explorer/num_explore
explorer/kl_q_pi_mean
explorer/kl_q_pi_max
explorer/fallback_rate
explorer/explore_length_mean
explorer/normal_length_mean
explorer/gap_mean
explorer/gap_std
explorer/gap_pos_mean
```

### 11.2 Reward / accuracy

```text
reward/score_base
reward/score_total
reward/pass_rate_group
reward/pass_rate_normal
reward/pass_rate_explore
```

### 11.3 Advantage modulation

```text
r2/weight_mean
r2/weight_std
r2/weight_explore_pos_mean
r2/weight_normal_mean
r2/adv_before_mean
r2/adv_after_mean
r2/adv_sign_flip_count   # should be 0
```

### 11.4 Ricci diagnostic

```text
rfpo/ricci_valid_mean
rfpo/ricci_invalid_mean
rfpo/degen_mean
rfpo/frontier_score_mean
rfpo/curvature_violation_mean

rfpo/ricci_valid_correct
rfpo/ricci_valid_wrong
rfpo/ricci_valid_explore_correct
rfpo/ricci_valid_explore_wrong
```

### 11.5 Off-policy ratio

```text
ppo/ratio_normal_mean
ppo/ratio_explore_mean
ppo/ratio_explore_std
ppo/ratio_explore_clip_frac
```

---

## 12. 最小实验矩阵

先不要跑大规模。用 Qwen3-0.6B / GSM8K / 1024-sample 设置验证。

### Stage 0：sanity check

| Run | 目的 |
|---|---|
| GRPO seed123 | 干净 baseline |
| R2 diagnostic-only | 确认 explorer 和 Ricci 指标接入，但不改训练 |

`diagnostic-only` 要求：

```text
score_total = score_base
advantages 不被改
只记录 explorer / gap / ricci
```

验收：

```text
pass_rate 应接近 GRPO
sample_type 字段正确
explore 样本数量正确
behavior_log_probs 非空
gap_explore > gap_normal
adv_sign_flip_count = 0
```

---

### Stage 1：explorer 本身是否有用

| Run | 目的 |
|---|---|
| GRPO | baseline |
| GRPO + high-temp explorer only | 排除 naive 多样采样 |
| GRPO + anti-reference explorer only | 测 explorer proposal 是否有价值 |

这里不启用 Ricci modulation：

```yaml
r2_grpo.enable: false
explorer.enable: true
```

但 explore 样本仍进入 GRPO 训练，使用 behavior logprob correction。

观察：

```text
pass_rate_explore vs pass_rate_normal
explore 是否更长、更乱
ratio_explore 是否过大
```

---

### Stage 2：gap weighting

| Run | 目的 |
|---|---|
| anti-reference explorer only | 对照 |
| explorer + gap advantage weighting | 测低概率正确轨迹是否值得加强 |

公式：

```text
A' = A × [1 + β × gap]
```

暂时不乘 Ricci。

---

### Stage 3：gap × Ricci weighting

| Run | 目的 |
|---|---|
| explorer + gap weighting | 对照 |
| explorer + gap × ricci_valid weighting | 验证 Ricci 是否能过滤无效探索 |
| explorer + gap × random_weight | 排除只是随机 reweight |

最终主方法：

```text
A' = A × [1 + β × gap × ricci_valid]
```

---

## 13. 成功标准

不要只看最终 accuracy，要看闭环是否成立。

### 13.1 最低标准

R2-GRPO 不应明显低于 GRPO：

```text
final/best val 不低于 GRPO 超过 1-2 个样本误差
```

### 13.2 有效探索证据

需要看到：

```text
explore 样本 gap 明显高于 normal
explore correct 样本存在非零比例
gap × ricci_valid 在 correct explore 样本上更高
R2 权重主要加强 positive-adv explore 样本
```

### 13.3 Ricci 有用的证据

比较：

```text
explorer + gap
vs
explorer + gap × ricci
vs
explorer + gap × random_weight
```

如果 `gap × ricci` 明显优于 `gap` 或更稳定，说明 Ricci 有价值。

### 13.4 如果没有提升

如果 explorer 产生的 correct 样本比例很低，说明探索太离谱。

应调低：

```text
gamma
num_explore_per_prompt
kl_cap
```

如果 explore 样本和 normal 太像，说明探索不足。

应调高：

```text
gamma
top_p
num_explore_per_prompt
```

---

## 14. 常见失败模式与修复

### 14.1 explore 输出质量很差

现象：

```text
pass_rate_explore ≈ 0
degen_explore 高
ratio_explore_clip_frac 高
```

修复：

```text
降低 gamma
降低 top_p
降低 num_explore_per_prompt
启用 fallback_to_policy
增加 KL cap 约束
```

### 14.2 explore 和 normal 没区别

现象：

```text
gap_explore ≈ 0
explore 文本和 normal 相似
```

修复：

```text
增大 gamma
提高 top_p
增加 explore 数量
使用 branch explorer
```

### 14.3 advantage weight 没效果

现象：

```text
r2/weight_mean ≈ 1
r2/weight_std ≈ 0
```

修复：

```text
检查 gap 是否全 0
检查 sample_type 是否正确
检查 ricci_valid 是否全 0
适度提高 beta_positive
```

### 14.4 训练不稳定

现象：

```text
ratio_explore_clip_frac 高
loss spike
val 降得厉害
```

修复：

```text
降低 weight_max 到 1.03
降低 beta_positive
增加 warmup_steps
降低 gamma
explore 样本从 4 降到 2
```

---

## 15. 不要做的事情

### 不要 1：把 Ricci 直接加进 reward

当前实验已显示 additive RFPO reward 不稳定。

### 不要 2：奖励靠近 success bank

这会变成 imitation，不符合扩大推理能力的 motivation。

### 不要 3：让 geometry 改变正确/错误主排序

geometry 只能调制 task advantage，不能把错答案变成正样本。

### 不要 4：只用 pass@k 证明探索

需要同时报告：

```text
pass@1 / greedy
pass@k
cost-normalized pass@k
explore correct rate
unique solution pattern
gap distribution
Ricci-valid explore ratio
```

---

## 16. 可选增强：Branch Explorer

如果 anti-reference 全程采样太不稳定，可以改为 branch explorer。

做法：

```text
1. 前半段使用 normal policy 生成 prefix
2. 在 step boundary 或固定 token 位置启用 explorer 采样 1-3 个 token / 一个短 span
3. 后续恢复 normal policy continuation
```

优点：

```text
局部探索，不会整条轨迹跑飞
更像“寻找不同推理分支”
```

配置示例：

```yaml
explorer:
  type: branch
  branch_after_tokens: [64, 128]
  branch_span: 8
  gamma: 0.3
```

这个作为第二阶段，不建议第一版直接做。

---

## 17. 可选增强：Orthogonal Activation Explorer

更强但实现更复杂。

思路：

```text
1. 收集 reference / SFT rollouts 的 hidden states
2. PCA 得到 reference dominant subspace U_ref
3. 生成 explore 样本时，在某层注入正交扰动：

   h' = h + ε × P_perp(ξ)
   P_perp = I - U_ref U_ref^T
```

优点：

```text
比 logit explorer 更接近“逃离原模型隐空间流形”
```

缺点：

```text
实现重
调参难
和 MRPO 的 SOE 有一定相似度
```

建议后续再做。

---

## 18. 论文叙事草稿

### 核心问题

Outcome reward tells the policy what is useful, but does not ensure that low-probability reasoning trajectories are visited during RLVR.

### 核心方法

We introduce an exploratory behavior policy that proposes low-probability reasoning trajectories beyond the reference model’s high-probability modes. Task rewards determine whether these trajectories are useful, while graph Ricci curvature regulates whether they are structurally valid. The target policy is updated with GRPO using Ricci-regulated advantage amplification for task-verified exploratory trajectories.

### 和 MRPO 的差异

MRPO uses spectral orthogonal exploration and effective-rank regularization to reshape latent reasoning trajectories.

R2-GRPO instead uses:

```text
anti-reference behavior policy
+ task-verified exploratory samples
+ Ricci-regulated advantage strength
```

它不依赖 response-level EffRank reward，也不把 geometry 当作 correctness proxy。

---

## 19. Agent 执行 checklist

### Phase A：代码接入

- [ ] 增加 explorer 配置。
- [ ] 实现 `r2_explorer.py`。
- [ ] rollout 时支持 normal + explore 混合采样。
- [ ] explore 样本记录 behavior logprob。
- [ ] batch 中记录 sample_type。
- [ ] 计算 exploration_gap。
- [ ] RFPO/Ricci 模块改为 diagnostic 输出，不改 reward。
- [ ] 实现 `r2_advantage.py`。
- [ ] 在 GRPO advantage 计算后应用 R2 weight。
- [ ] 确认 advantage sign 不翻转。
- [ ] wandb 增加日志。

### Phase B：sanity run

- [ ] diagnostic-only 能跑通。
- [ ] gap_explore > gap_normal。
- [ ] ratio_explore 合理。
- [ ] no sign flip。
- [ ] val 不明显掉。

### Phase C：实验矩阵

- [ ] GRPO seed123。
- [ ] high-temp explorer only。
- [ ] anti-reference explorer only。
- [ ] anti-reference + gap weighting。
- [ ] anti-reference + gap × Ricci weighting。
- [ ] random weighting 对照。

---

## 20. 最终提醒

第一版目标不是马上显著超过 GRPO，而是验证闭环：

```text
explorer 是否真的生成低概率样本？
这些低概率样本中是否有 task-correct 样本？
Ricci 是否能区分结构可信和结构无效的探索？
gap × Ricci 调制是否至少不伤害 GRPO，并比 gap-only 更稳？
```

如果这四个问题有三个成立，这个方向值得继续扩大实验。
