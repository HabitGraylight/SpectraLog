# SpectraLog 项目进度

> 最后更新：2026-05-17

---

## 一句话概括

在 GRPO 强化学习训练 LLM 的过程中，通过**流形有效秩**监测和引导隐状态表示空间，加入谱正则化与流形健康奖励，提升数学推理任务的训练效果。

---

## 核心创新点

### 1. 有效秩 (Effective Rank) 作为流形健康指标

**问题**：RLVR 训练中，模型的隐状态表示可能坍缩到低维子空间（mode collapse），导致泛化能力下降。

**方法**：对每条 response 的 hidden states `H ∈ R^{L×D}` 计算"有效秩"：

```
中心化 → 协方差矩阵 C = H̃ᵀH̃/(L-1) → 特征分解 → 谱熵 S = -Σ(pᵢ log pᵢ) → eff_rank = exp(S)
```

- `rank_eff ≈ 1`：表示坍缩，只用到了极少的表示维度
- `rank_eff ≈ min(L,D)`：表示在流形上充分探索

**技术优势**：采用协方差矩阵 + `eigvalsh`（O(D²)），而非直接 SVD（O(L·D²)），对 0.6B 模型（D=1024）快 5-10 倍。

### 2. 流形健康奖励 (Manifold Health Reward) — Reward 端

在任务奖励（如 GSM8K 对/错）基础上叠加一个流形维度的奖励信号：

```
spectral_reward = α · log(eff_rank + 1)
total_reward = task_reward + spectral_reward
```

**设计理由**：
- `log(eff_rank + 1)` 天然饱和，不会因 rank_eff 异常大导致奖励爆炸
- 对早期训练友好（低秩时也能给正梯度）
- 不需要手动设定 `rank_base` 基准值

### 3. 谱正则化 (Spectral Regularization) — Policy Loss 端

在策略损失中加入 Frobenius 范数平滑项，充当 Jacobian 谱平滑的代理：

```
policy_loss = ppo_loss + λ_spectral · ‖H‖_F
```

支持两种模式：
- **固定 λ**：手动设 `spectral_lambda=1e-4`
- **动态自适应 λ**：基于梯度范数比值自动调节
  ```
  λ = η · ‖∇ppo_loss‖ / (‖∇spectral_loss‖ + ε)
  ```

### 4. 双端协同设计

| 维度 | Reward 端 (外在驱动) | Policy 端 (内在约束) |
|------|---------------------|---------------------|
| 机制 | 流形健康奖励 | 谱正则化 |
| 信号方向 | 正向鼓励高维探索 | 正向约束隐状态平滑 |
| 消融 | 可独立开关 | 可独立开关 |

两端的创新可以**独立**也可以**联合**使用，通过消融实验验证各自的贡献。

---

## 实现状态

### 代码改动（5 个文件，~158 行新增）

| 文件 | 改动 | 状态 |
|------|------|------|
| `verl/workers/actor/dp_actor.py` | 有效秩计算 + 谱正则化 + 隐状态提取 | ✅ 完成 |
| `verl/workers/fsdp_workers.py` | rank_eff 跨进程传递接口 | ✅ 完成 |
| `verl/trainer/ppo/ray_trainer.py` | manifold reward 触发逻辑 | ✅ 完成 |
| `verl/workers/reward_manager/naive.py` | 流形奖励计算（同步路径） | ✅ 完成 |
| `verl/experimental/reward_loop/reward_manager/naive.py` | 流形奖励计算（异步路径）+ response logging | ✅ 完成 |

### 配置文件

| 文件 | 用途 | 状态 |
|------|------|------|
| `config_spectralog.yaml` | SpectraLog 专用 Hydra 配置 | ✅ 完成 |
| `run_spectralog_training.sh` | 一键训练脚本 | ✅ 完成 |
| `run_qwen3_0.6b_grpo_gsm8k.sh` | 原始 GRPO baseline 脚本 | ✅ 完成 |

### 质量检查

| 检查项 | 状态 |
|--------|------|
| 静态错误检查 | ✅ 0 个错误 |
| 向后兼容性 | ✅ 默认禁用，无性能开销 |
| 配置完整性 | ✅ |

---

## 实验进度

### 实验设计（消融矩阵）

| 实验组 | spectral_lambda | manifold.alpha | 目的 | 状态 |
|--------|----------------|----------------|------|------|
| Baseline (GRPO) | 0.0 | disable | 原始性能基准 | 🔲 未跑 |
| Reward Only | 0.0 | 0.1 | 流形奖励单独效果 | 🔲 未跑 |
| Reg Only | 1e-4 | disable | 谱正则化单独效果 | 🔲 未跑 |
| **Full SpectraLog** | 1e-4 | 0.1 | 完整方法 | 🔲 未跑 |

### 训练记录

| 日期 | 配置 | 结果 | 备注 |
|------|------|------|------|
| 2026-03-10 ~ 03-12 | 多次尝试 | 日志为空 | 训练未成功完成，可能环境/GPU 问题 |

### 待完成

- [ ] 排查训练启动失败原因
- [ ] 跑通 Baseline 实验
- [ ] 跑通 Full SpectraLog 实验
- [ ] 完成四组消融对比
- [ ] wandb 仪表盘监控 rank_eff 演化趋势
- [ ] 论文撰写

---

## 技术架构

```
数据流:

Actor Forward → hidden_states [B, L, D]
                    ↓
         _calculate_spectral_efficiency_batch
                    ↓
              rank_eff [B] (标量)
                    ↓
        ray_trainer → batch.batch["rank_eff"]
                    ↓
    Reward Manager → spectral_reward = α · log(rank_eff + 1)
                    ↓
         total_reward = task_reward + spectral_reward
                    ↓
    Policy Update → policy_loss += λ · ‖H‖_F
```

### 关键超参数

| 参数 | 位置 | 默认值 | 建议范围 | 说明 |
|------|------|--------|----------|------|
| `spectral_lambda` | actor config | 0.0 | 1e-4 ~ 1e-3 | 谱正则化系数 |
| `spectral_dynamic_lambda` | actor config | false | - | 启用自适应 λ |
| `spectral_dynamic_eta` | actor config | 0.1 | 0.05 ~ 0.2 | 自适应 λ 缩放因子 |
| `manifold_health.enable` | reward config | false | - | 启用流形奖励 |
| `manifold_health.alpha` | reward config | 0.0 | 0.05 ~ 0.2 | 对数增益系数 |

### 基础模型与数据

- **模型**: Qwen3-0.6B（SFT 冷启动）
- **任务**: GSM8K 数学推理
- **算法**: GRPO (Group Relative Policy Optimization)
- **框架**: 基于 verl（字节跳动）修改

---

## 监控指标 (wandb)

### Actor 端
- `actor/spectral_loss`: Frobenius 范数损失
- `actor/spectral_lambda`: 当前使用的正则化系数
- `actor/policy_loss`: 含正则项的策略损失

### Reward 端
- `rank_eff`: 有效秩原始值（期望随训练上升）
- `spectral_reward`: 光谱奖励增益
- `score_base`: 基础任务奖励
- `score_total`: 总奖励

### 期望趋势
- Early (Epoch 1-3): rank_eff 10~30, spectral_reward +0.15~0.30
- Mid (Epoch 4-7): rank_eff 30~60, spectral_reward +0.30~0.40
- Late (Epoch 8-10): rank_eff 50~80, spectral_reward +0.35~0.45
