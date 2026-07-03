# RFPO 小模型验证实现说明（基于 verl / GRPO）

> 目标读者：代码助手 / 实现者  
> 验证规模：Qwen3-0.6B + GSM8K + GRPO  
> 方法代号：**RFPO = Ricci Frontier Policy Optimization**  
> 当前目标：先做一个最小可行验证版，证明“曲率引导的 frontier exploration”是否有信号；不要一开始做复杂理论版或可导曲率正则。

---

## 0. 一句话目标

在 GRPO 训练中，不再使用 effective rank 作为主几何奖励，而是把每条 response 表示成 **reasoning step trajectory graph**，用离散 Ollivier-Ricci 曲率判断当前 rollout 是否在“成功推理区域的边界”上进行有效探索。

核心不是“靠近正确推理轨迹”，而是：

> **不奖励靠近 success core；只奖励在 success frontier 附近、且局部曲率合法的新探索；惩罚明显 off-manifold 的跳跃。**

---

## 1. 为什么要改：文章来龙去脉

### 1.1 原始 SpectraLog 思路

之前的 SpectraLog 版本在 GRPO 中提取 hidden states，计算 response 的 effective rank，然后加入：

```text
spectral_reward = alpha * log(eff_rank + 1)
```

并在 policy loss 侧加入谱正则：

```text
policy_loss = grpo_loss + lambda_spectral * ||H||_F
```

这个版本的直觉是：RLVR 训练中模型表示可能坍缩到低维子空间，所以用 effective rank 监控并鼓励表示空间“更健康”。

### 1.2 为什么暂时不继续 effective rank 主线

effective rank 的主 insight 是“提升/维持高维 reasoning trajectory”。这个方向和 MRPO 类工作相似度较高，容易被认为只是换了实现方式。

更关键的是，**高维不等于有效探索**。如果只奖励 rank 或几何复杂度，模型可能学会制造无意义的 hidden-state 变化，而不是学会新的推理路径。

因此，新方向不再问：

```text
How to make reasoning trajectories higher-dimensional?
```

而是问：

```text
How to decide which exploration directions are valid?
```

### 1.3 RFPO 的核心动机

GRPO / RLVR 中通常有：

- outcome reward：最终答案对不对；
- KL constraint：不要离 reference policy 太远；
- entropy / diversity：鼓励分布扩散。

但这些信号都没有显式建模：

> 当前 rollout 是沿着有效推理结构的边界探索，还是无效地跳出了推理结构？

RFPO 的主张：

> 用 step-level trajectory graph 上的离散 Ricci 曲率，区分 **valid frontier exploration** 和 **invalid off-manifold jump**。

---

## 2. 方法核心定义

### 2.1 把 response 变成 step trajectory

对于每条 response：

```text
response y = [step_1, step_2, ..., step_T]
```

每个 step 得到一个 pooled hidden representation：

```text
z_t = normalize(mean_pool(hidden_states_of_step_t))
```

推荐第一版使用规则切分：

- 按换行、句号、分号、`Therefore`、`Thus`、`So`、`Step` 等切分；
- 过滤太短 step；
- 如果切分失败，fallback 到固定 token window；
- 每条 response 最多保留 `max_steps` 个 step，例如 12 或 16。

### 2.2 三类区域：core / frontier / off

维护一个 success bank：

```text
B_success = historically correct reasoning step embeddings
```

对每个当前 step `z_t`，计算到 success bank 的最近距离：

```text
d_success(z_t) = min_{s in B_success} d(z_t, s)
```

根据 success bank 内部的 kNN 距离分布，定义两个阈值：

```text
q_low, q_high
```

然后分区：

```text
core:      d_success < q_low
frontier:  q_low <= d_success <= q_high
off:       d_success > q_high
```

关键设计：

- **core 不奖励**：太接近已有成功轨迹，容易变成 imitation；
- **frontier 奖励**：靠近成功区域边界，但不是简单复述；
- **off 惩罚**：离成功区域太远，且局部结构异常，视为无效探索。

### 2.3 用 Ollivier-Ricci 曲率判断 frontier 是否合法

对当前 rollout 的 temporal edge：

```text
e_t = (z_t, z_{t+1})
```

在局部图中计算 Ollivier-Ricci curvature：

```text
kappa(u, v) = 1 - W_1(m_u, m_v) / d(u, v)
```

其中：

- `m_u`：节点 `u` 的 kNN 邻域上的均匀分布；
- `m_v`：节点 `v` 的 kNN 邻域上的均匀分布；
- `W_1`：两个邻域分布之间的 1-Wasserstein 距离；
- `d(u, v)`：推荐使用 `1 - cosine(u, v)` 或 L2 distance。

实现上第一版用 **Sinkhorn 近似**，不要精确 LP。

### 2.4 不直接奖励曲率越大

不要写：

```text
R_curv = kappa
```

因为曲率本身不是越大越好。

使用 curvature band：

```text
ValidCurvature(e) = exp(-BandPenalty(kappa(e); kappa_low, kappa_high))

BandPenalty(kappa; a, b) = ReLU(a - kappa) + ReLU(kappa - b)
```

`kappa_low, kappa_high` 从 success frontier edges 的曲率分布估计，例如 10% 和 90% 分位数。

---

## 3. RFPO reward 公式

第一版建议只在 reward 端做，不做可导 policy loss 正则。

### 3.1 完整 reward

```text
R_total_i = R_task_i
          + beta * U_group * R_frontier_i
          - lambda_invalid * R_invalid_i
          - gamma_degen * R_degen_i
```

其中：

```text
U_group = pass_rate_group * (1 - pass_rate_group)
```

`U_group` 是组内学习潜力：

- 一个 prompt 的 group 全错：探索信号可能太盲，降低几何奖励；
- group 全对：不需要强探索；
- group 半对半错：最值得探索，几何奖励最大。

### 3.2 frontier reward

```text
R_frontier_i = mean_t [
    Frontier(z_t) * ValidCurvature(e_t) * Novelty(z_t)
]
```

其中：

```text
Frontier(z_t) = 1[q_low <= d_success(z_t) <= q_high]
```

`Novelty(z_t)` 用来防止在同一 frontier 附近反复打转：

```text
Novelty(z_t) = clip(min_distance(z_t, B_recent_explored), 0, novelty_cap)
```

第一版可以先把 `Novelty` 设成 1，只做 frontier + curvature；第二版再加入 recent explored bank。

### 3.3 invalid penalty

```text
R_invalid_i = mean_t [
    1[d_success(z_t) > q_high] * BandPenalty(kappa(e_t); kappa_low, kappa_high)
]
```

也可以更简单：

```text
R_invalid_i = off_ratio + curvature_violation_mean
```

### 3.4 degen penalty

为了避免明显格式退化，保留轻量规则惩罚：

```text
R_degen = punctuation_ratio
        + repeated_ngram_ratio
        + empty_step_ratio
        + excessive_length_penalty
```

注意：`R_degen` 不是论文主创新，只是工程 guardrail。

---

## 4. 最小验证路线

### Phase 0：Diagnostic only，不改 reward

先只记录 RFPO 指标，不参与训练。

目标是验证：

```text
正确 response、错误 response、退化 response 的 frontier / curvature 指标是否有差异。
```

需要记录：

```text
rfpo/frontier_ratio
rfpo/core_ratio
rfpo/off_ratio
rfpo/kappa_mean
rfpo/kappa_min
rfpo/kappa_std
rfpo/curvature_violation
rfpo/invalid_score
rfpo/degen_score
rfpo/bank_size
```

如果这些指标完全不能区分 response 类型，就不要急着进 Phase 1。

### Phase 1：Reward only

在 reward manager 中加入：

```text
R_total = R_task + beta * U_group * R_frontier - lambda_invalid * R_invalid
```

不要动 policy loss。

### Phase 2：可选 curvature trust region

如果 Phase 1 有信号，再考虑：

```text
L_total = L_GRPO + lambda_curv * D(P_kappa_policy, P_kappa_success)
```

第一版不要做这个，避免复杂度过高。

---

## 5. 需要修改的 verl 文件与原因

下面按最小实现版本列出需要修改的位置。

---

### 5.1 `verl/workers/actor/dp_actor.py`

#### 需要做什么

复用原来 hidden states 提取路径，但不再只计算 `rank_eff`，而是提取 step-level embeddings：

```text
rfpo_step_embeds: Tensor[B, S_max, D]
rfpo_step_mask:   BoolTensor[B, S_max]
```

建议增加函数：

```python
_extract_rfpo_step_embeddings_batch(
    input_ids,
    response_mask,
    hidden_states,
    tokenizer=None,
    max_steps=12,
    min_step_tokens=4,
    segmentation_mode="rule_or_window",
) -> (step_embeds, step_mask)
```

#### 为什么在 actor 侧做

不要把完整 hidden states `[B, L, D]` 传到 reward manager，太占显存/通信。

只传压缩后的 step embeddings：

```text
B * S_max * D
```

例如：

```text
B=64, S_max=12, D=1024, bf16
约 1.5MB
```

可接受。

#### step 切分建议

优先规则切分：

- newline token；
- period / semicolon / colon；
- `Therefore`, `Thus`, `So`, `Step` 对应文本规则；
- 如果 actor 侧不方便 decode 文本，可以先用 token-level fallback。

fallback：

```text
按照 response 有效 token 平均切成 S_max 个 window
```

第一版允许粗糙，因为我们先验证信号。

#### 输出要求

把以下字段加入 batch：

```python
batch.batch["rfpo_step_embeds"] = step_embeds.detach().to(torch.float16).cpu()
batch.batch["rfpo_step_mask"] = step_mask.detach().cpu()
```

如果现有 DataProto 不适合直接存 CPU tensor，需要按当前 `rank_eff` 的跨进程传递方式扩展。

---

### 5.2 `verl/workers/fsdp_workers.py`

#### 需要做什么

确保 actor worker 生成/forward 后返回的 batch 中包含：

```text
rfpo_step_embeds
rfpo_step_mask
```

并在 Ray/FSDP worker 到 trainer 的路径上不被丢弃。

#### 为什么要改

原来只传 `rank_eff [B]` 这种标量；RFPO 需要传 compact step embedding tensor。这个字段必须从 actor 侧一路进入 trainer/reward manager。

#### 注意

如果通信压力大，可以加配置：

```yaml
actor_rollout_ref.actor.rfpo.step_embed_dtype: "float16"
actor_rollout_ref.actor.rfpo.max_steps: 12
```

---

### 5.3 `verl/trainer/ppo/ray_trainer.py`

#### 需要做什么

在 reward 计算前，确保 batch 包含：

```text
batch.batch["rfpo_step_embeds"]
batch.batch["rfpo_step_mask"]
```

并传给 reward manager。

同时在 wandb / logger 中增加 RFPO 指标：

```text
reward/rfpo_reward
reward/rfpo_frontier
reward/rfpo_invalid
reward/rfpo_degen
rfpo/frontier_ratio
rfpo/core_ratio
rfpo/off_ratio
rfpo/kappa_mean
rfpo/kappa_std
rfpo/kappa_min
rfpo/curvature_violation
rfpo/bank_size
rfpo/group_pass_rate
```

#### 为什么要改

trainer 是 rollout batch、task reward、group 信息、最终 reward 汇总的中心。RFPO 的 group uncertainty：

```text
U_group = pass_rate * (1 - pass_rate)
```

最好在 reward manager 或 trainer 里基于同一 prompt 的 group reward 计算。

---

### 5.4 `verl/workers/reward_manager/naive.py`

#### 需要做什么

实现 RFPO reward 的同步路径。

建议新增类：

```python
class RicciFrontierReward:
    def __init__(self, config):
        self.success_bank = StepEmbeddingBank(...)
        self.recent_bank = StepEmbeddingBank(...)
        ...

    def compute(self, batch, task_scores, group_ids=None):
        ...
        return rfpo_reward, metrics
```

核心流程：

```text
1. 读取 rfpo_step_embeds / rfpo_step_mask
2. 根据 task_scores 更新 success_bank
3. 如果 bank 未 warmup，返回 0 reward，只记录指标
4. 计算每个 step 到 success_bank 的 d_success
5. 标记 core / frontier / off
6. 构建局部 kNN 邻域
7. 对 temporal edges 计算 kappa
8. 计算 R_frontier / R_invalid / R_degen
9. 按 group pass rate 调整 beta
10. 返回 final shaped reward
```

#### 为什么要改

reward manager 是 task reward 和 shaped reward 合成的位置。RFPO 第一版应当是 non-differentiable reward shaping，不需要改训练 loss。

#### bank warmup

新增配置：

```yaml
reward_model.rfpo.bank_warmup_steps: 100
reward_model.rfpo.min_success_bank_size: 512
```

在 warmup 不足时：

```text
rfpo_reward = 0
只记录 diagnostic metrics
```

---

### 5.5 `verl/experimental/reward_loop/reward_manager/naive.py`

#### 需要做什么

如果当前训练脚本使用异步 reward loop，也要同步加入 RFPO reward。

#### 为什么要改

原 SpectraLog 已经同时修改了同步路径和异步路径；RFPO 也要保持两条路径行为一致，避免换训练模式后 reward 不一致。

---

### 5.6 新增工具文件：`verl/utils/rfpo_curvature.py`

建议新建工具文件，避免把复杂逻辑塞进 reward manager。

包含以下函数：

```python
def pairwise_cosine_distance(x, y):
    ...

def build_knn(query, bank, k):
    ...

def sinkhorn_w1(mu, nu, cost, epsilon=0.05, n_iters=20):
    ...

def ollivier_ricci_edge(u, v, neigh_u, neigh_v):
    ...

def compute_temporal_edge_curvatures(step_embeds, step_mask, bank, k):
    ...

def band_penalty(kappa, low, high):
    ...

def compute_frontier_scores(...):
    ...
```

#### 为什么新增工具文件

RFPO 的曲率计算逻辑会变长，单独放工具文件便于：

- 单元测试；
- profiling；
- 替换近似算法；
- 后续扩展到 curvature trust region。

---

### 5.7 新增工具文件：`verl/utils/rfpo_bank.py`

建议新建 memory bank：

```python
class StepEmbeddingBank:
    def __init__(self, max_size, dim, device="cpu", dtype=torch.float16):
        ...

    def add(self, embeddings, mask):
        ...

    def sample(self, n):
        ...

    def nearest_distance(self, query):
        ...

    def recompute_thresholds(self):
        ...
```

需要维护：

```text
success_bank
recent_explored_bank
optional_fail_bank
optional_degen_bank
```

第一版只需要：

```text
success_bank
recent_explored_bank
```

#### 为什么要有 bank

RFPO 的 frontier 定义依赖历史正确 step embeddings。没有 bank 就只能在 batch 内比较，信号太弱。

---

### 5.8 配置文件：新增或复制 `config_rfpo.yaml`

在原 GRPO/SpectraLog 配置上增加：

```yaml
actor_rollout_ref:
  actor:
    rfpo:
      enable: true
      extract_step_embeddings: true
      hidden_layer: -1
      max_steps: 12
      min_step_tokens: 4
      segmentation_mode: "rule_or_window"
      step_pooling: "mean"
      step_embed_dtype: "float16"

reward_model:
  rfpo:
    enable: true
    log_only: true            # Phase 0 先设 true
    beta: 0.05
    lambda_invalid: 0.05
    gamma_degen: 0.01

    bank_warmup_steps: 100
    min_success_bank_size: 512
    success_bank_size: 8192
    recent_bank_size: 4096

    k_neighbors: 8
    max_anchors_per_batch: 256
    distance: "cosine"

    q_low_percentile: 40
    q_high_percentile: 85
    kappa_low_percentile: 10
    kappa_high_percentile: 90

    sinkhorn_epsilon: 0.05
    sinkhorn_iters: 20

    group_uncertainty: true
    degen_penalty: true
```

Phase 0：

```yaml
reward_model.rfpo.log_only: true
```

Phase 1：

```yaml
reward_model.rfpo.log_only: false
```

---

### 5.9 训练脚本：新增 `run_qwen3_0.6b_grpo_gsm8k_rfpo.sh`

基于原 GRPO baseline 脚本复制一份，改配置为：

```text
config_rfpo.yaml
```

建议先跑：

```text
Phase 0 diagnostic: 200~500 update steps
Phase 1 reward:     small run, compare baseline
```

---

## 6. 关键实现细节

### 6.1 曲率计算的局部图

对一个 batch，不要全局建大图。使用：

```text
current batch step nodes + sampled success anchors + recent explored anchors
```

例如：

```text
current steps: <= B * S_max
success anchors: 256
recent anchors: 128
```

然后对当前 rollout 的 temporal edges 计算 curvature。

### 6.2 Sinkhorn 近似

局部邻域大小 `k=8` 即可。

对每条 edge `(u, v)`：

```python
neigh_u = kNN(u)
neigh_v = kNN(v)
C = pairwise_distance(neigh_u, neigh_v)  # [k, k]
mu = uniform(k)
nu = uniform(k)
W1 = sinkhorn_w1(mu, nu, C)
kappa = 1 - W1 / (distance(u, v) + eps)
```

### 6.3 如果曲率太慢

降级策略：

1. 每 N 个 update 计算一次 RFPO；
2. 每条 response 只采样最多 4 条 temporal edges；
3. `k_neighbors` 从 8 降到 4；
4. `max_anchors_per_batch` 从 256 降到 128；
5. Phase 0 先只算 diagnostic，不加 reward。

### 6.4 初始 bank 为空怎么办

如果：

```text
success_bank_size < min_success_bank_size
```

则：

```text
rfpo_reward = 0
只更新 bank 和日志
```

不要在 bank 不稳定时给 reward。

### 6.5 不要奖励 success core

这是最重要的设计原则。

错误写法：

```text
reward = similarity(current_step, success_bank)
```

正确写法：

```text
reward = frontier_indicator * valid_curvature * novelty
```

也就是：

```text
core: no extra reward
frontier: reward if curvature valid
off: penalty if invalid
```

---

## 7. 实验设计

### 7.1 最小实验矩阵

第一阶段只做 0.6B：

| 实验 | 目的 |
|---|---|
| GRPO baseline | 原始基准 |
| SpectraLog / effective-rank reward | 对比旧几何奖励 |
| RFPO diagnostic only | 验证曲率/frontier 指标是否有信号 |
| RFPO reward | 验证是否提升稳定性和推理表现 |

### 7.2 需要看的指标

任务指标：

```text
GSM8K accuracy
pass@1
response length
format error rate
```

几何指标：

```text
rfpo/frontier_ratio
rfpo/core_ratio
rfpo/off_ratio
rfpo/kappa_mean
rfpo/kappa_std
rfpo/curvature_violation
rfpo/invalid_score
rfpo/bank_size
```

探索指标：

```text
unique_solution_pattern_count
average embedding distance from SFT/reference
self-BLEU or n-gram diversity
```

退化指标：

```text
punctuation_ratio
repeated_ngram_ratio
empty_step_ratio
excessive_length_rate
```

### 7.3 Phase 0 成功标准

先不看 accuracy，只看几何指标是否有解释性。

希望看到：

```text
correct responses:
  frontier_ratio moderate
  off_ratio low
  curvature_violation low/moderate

wrong but structured responses:
  frontier_ratio exists
  curvature_violation higher

degenerate responses:
  off_ratio high
  curvature_violation high
  degen_score high
```

如果完全没有区分度，需要调整：

- step segmentation；
- embedding layer；
- kNN 距离；
- q_low/q_high；
- curvature approximation。

---

## 8. 代码助手实现顺序

建议按这个顺序实现，避免一次性改太多。

### Step A：配置开关

先加 config，不改变默认行为：

```yaml
reward_model.rfpo.enable: false
actor_rollout_ref.actor.rfpo.enable: false
```

保证原 GRPO baseline 不受影响。

### Step B：actor 输出 step embeddings

实现：

```text
rfpo_step_embeds
rfpo_step_mask
```

先不算曲率，只确认 shape、通信、日志无错误。

### Step C：reward manager 读取并记录基本距离指标

实现 success bank 和 `d_success`，记录：

```text
core_ratio/frontier_ratio/off_ratio
```

### Step D：加入曲率 diagnostic

实现 kNN + Sinkhorn + kappa，记录曲率指标。

### Step E：打开 RFPO reward

将：

```text
rfpo_reward
```

加入总 reward。

### Step F：做消融和调参

调：

```text
beta
lambda_invalid
q_low/q_high
k_neighbors
bank size
```

---

## 9. 伪代码

### 9.1 actor 侧

```python
if cfg.actor.rfpo.enable and cfg.actor.rfpo.extract_step_embeddings:
    hidden = outputs.hidden_states[cfg.actor.rfpo.hidden_layer]
    step_embeds, step_mask = extract_step_embeddings(
        input_ids=input_ids,
        response_mask=response_mask,
        hidden_states=hidden,
        max_steps=cfg.actor.rfpo.max_steps,
        min_step_tokens=cfg.actor.rfpo.min_step_tokens,
        pooling=cfg.actor.rfpo.step_pooling,
    )
    batch.batch["rfpo_step_embeds"] = step_embeds.detach().to(torch.float16).cpu()
    batch.batch["rfpo_step_mask"] = step_mask.detach().cpu()
```

### 9.2 reward manager 侧

```python
task_scores = compute_task_scores(batch)

if cfg.reward_model.rfpo.enable:
    rfpo_reward, rfpo_metrics = ricci_frontier_reward.compute(
        batch=batch,
        task_scores=task_scores,
        group_ids=batch.non_tensor_batch.get("uid", None),
    )

    if cfg.reward_model.rfpo.log_only:
        total_scores = task_scores
    else:
        total_scores = task_scores + rfpo_reward
else:
    total_scores = task_scores
```

### 9.3 RFPO compute

```python
def compute(batch, task_scores, group_ids):
    z = batch.batch["rfpo_step_embeds"]  # [B, S, D]
    m = batch.batch["rfpo_step_mask"]    # [B, S]

    # 1. update success bank
    success_mask = task_scores > success_threshold
    success_bank.add(z[success_mask], m[success_mask])

    # 2. warmup
    if success_bank.size < min_success_bank_size:
        return zeros_like(task_scores), diagnostic_metrics

    # 3. compute nearest distance to success bank
    d_success = success_bank.nearest_distance(z, m)

    # 4. region classification
    core = d_success < q_low
    frontier = (d_success >= q_low) & (d_success <= q_high)
    off = d_success > q_high

    # 5. curvature on temporal edges
    kappa = compute_temporal_curvature(z, m, success_bank, recent_bank)

    # 6. curvature validity
    curv_penalty = band_penalty(kappa, kappa_low, kappa_high)
    valid_curv = exp(-curv_penalty)

    # 7. reward
    r_frontier = mean_over_steps(frontier[:, :-1] * valid_curv)
    r_invalid = mean_over_steps(off[:, :-1] * curv_penalty)

    # 8. group uncertainty
    u_group = compute_group_uncertainty(task_scores, group_ids)

    rfpo_reward = beta * u_group * r_frontier - lambda_invalid * r_invalid

    # 9. update recent bank
    recent_bank.add(z, m)

    return rfpo_reward, metrics
```

---

## 10. 调参建议

0.6B 第一版建议：

```yaml
max_steps: 12
min_step_tokens: 4
k_neighbors: 8
max_anchors_per_batch: 256
success_bank_size: 8192
recent_bank_size: 4096
bank_warmup_steps: 100
min_success_bank_size: 512

beta: 0.03 ~ 0.08
lambda_invalid: 0.03 ~ 0.10
gamma_degen: 0.005 ~ 0.02
```

如果 reward 干扰过强：

```text
降低 beta
提高 bank_warmup_steps
开启 log_only
降低 group_uncertainty 上限
```

如果没有信号：

```text
调整 step segmentation
换 hidden_layer，例如 -2 或 -4
调 q_low/q_high
调 k_neighbors
使用 mean pooling 而不是 last-token pooling
```

---

## 11. 预期论文表述

方法最终可以写成：

> We propose Ricci Frontier Policy Optimization, a geometry-guided exploration framework for RLVR. Instead of maximizing representation dimensionality or pulling rollouts toward known successful trajectories, RFPO identifies the frontier of successful reasoning regions and rewards novel rollouts that expand along curvature-consistent local structures, while penalizing off-manifold jumps.

中文解释：

> 我们不是让模型更高维，也不是让模型模仿正确轨迹；我们用离散 Ricci 曲率找到成功推理区域的“合法边界”，鼓励模型沿这个边界探索新的推理路径。

---

## 12. 最重要的实现原则

1. **不要奖励靠近 success bank。**  
   靠近 success core 不给额外奖励，否则会变成 imitation。

2. **先 diagnostic，再 reward。**  
   如果曲率指标没有区分度，不要强行训练。

3. **第一版不做可导曲率 loss。**  
   只做 reward-side shaping，减少工程风险。

4. **默认关闭，保证 baseline 不受影响。**

5. **所有 RFPO 指标都要打日志。**  
   这比一开始追 accuracy 更重要。

---

## 13. 最小交付清单

代码助手完成后，至少应提供：

- [ ] `actor` 能输出 `rfpo_step_embeds` 和 `rfpo_step_mask`
- [ ] `reward_manager` 能读取 RFPO tensor
- [ ] success bank 能正确更新
- [ ] diagnostic 指标能正常上报
- [ ] `log_only=true` 时不改变原始 reward
- [ ] `log_only=false` 时加入 RFPO reward
- [ ] baseline 配置默认不启用 RFPO
- [ ] 新增 `config_rfpo.yaml`
- [ ] 新增 `run_qwen3_0.6b_grpo_gsm8k_rfpo.sh`
- [ ] 至少跑通一个 0.6B diagnostic 小实验

