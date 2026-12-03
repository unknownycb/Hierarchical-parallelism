# 分层远距离规划实验汇报

**日期**：2026-12-01  
**环境**：Cube，`goal_offset = 100`  
**协议**：episode 级 5% held-out，固定 offset，四阶段并行规划

---

## 0. 一句话总结

本文把远距离任务拆成 **高层 latent 子目标预测 + 低层无物理状态 LEAP 四段并行规划**：高层一次预测 `t+25/t+50/t+75` 三个子目标，低层一次性并行规划四段 25 步动作，执行时按 latent 距离阈值切换。Cube 100 个 held-out 任务上，分层规划成功率为 **74%**，高于无物理 flat LEAP 的 **58%**；但诊断表明，当前主要瓶颈已经转移到**四段并行开环执行的误差累计**，而不是高层预测精度。

---

## 1. 分层规划的 idea 与创新点

### 1.1 问题

LEAP 的低层规划 horizon 是 25 步：

```text
z_t -> z_g
```

当 `goal_offset = 100` 时，低层一次规划看不到 100 步之后的目标，必须反复执行、反复重规划。直接做法是 flat LEAP：

```text
每 25 步重新规划一次，直到 goal
```

但 flat 方法没有显式的中间阶段，长距离任务容易在中途偏离。

### 1.2 核心 idea

把 100 步任务拆成四个阶段：

```text
z_t  -> g1 -> g2 -> g3 -> z_g
       t+25  t+50  t+75  t+100
```

- **高层**：输入 `z_t, z_g`，一次预测三个中间子目标 `g1,g2,g3`；
- **低层**：对四段分别做无物理状态 LEAP 规划；
- **并行**：四段动作在一次 solver 调用中全部规划完（内部按 batch_size 分块）；
- **执行**：按段执行，前三个子目标用 latent 距离阈值提前切换，最后一段用环境默认 `terminated` 判断成功。

![四阶段并行分层规划](images/pipeline.png)

### 1.3 创新点

1. **四阶段并行规划**  
   不是“每 25 步重新规划一次”，而是在任务开始时一次性规划四段动作，保留多阶段结构，同时减少在线规划次数。

2. **高层 latent 子目标预测**  
   不预测完整动作，只预测 `t+25/t+50/t+75` 的 latent 子目标；低层 LEAP 负责把子目标变成动作。

3. **无物理状态的低层规划**  
   低层 planner 只使用 `pixels`、`goal`、`terminated`，不使用 `proprio/observation` 等物理状态；物理状态只用于环境 reset 和 task 配置。

4. **latent-start LEAP**  
   在原有 LEAP 基础上增加 `solve_latents(z_start, z_goal)`：支持从预测子目标 `g1/g2/g3` 直接开始规划，而不需要先解码成图像。

5. **严格的 held-out 与长距离协议**  
   - 只从 5% held-out episodes 抽起点；
   - 固定 offset=100；
   - 过滤“起点已经成功”的退化样本；
   - 所有方法共用同一批起点。

---

## 2. 高层规划器：潜在子目标预测

### 2.1 任务定义

输入：

```text
z_t ∈ R^192
z_g ∈ R^192
```

输出：

```text
g1 ≈ z_{t+25}
g2 ≈ z_{t+50}
g3 ≈ z_{t+75}
```

其中 latent 来自冻结的 LeWM 视觉编码器。

### 2.2 模型结构

采用 **共享 trunk + 3 个 head + 锚定残差**：

```text
base_k = z_t + α_k (z_g - z_t),  α_k = k/4, k=1,2,3
g_k = base_k + head_k(trunk([z_t, z_g]))
```

- 输入：384 维；
- trunk：3 层 MLP，hidden=512，LayerNorm + SiLU + Dropout(0.1)；
- 3 个输出 head，每个 192 维；
- 参数量：**1,020,992**；
- 输出：`(B, 3, 192)`。

锚定残差的作用是让模型从线性插值出发，只学习“相对线性插值的修正”。

### 2.3 训练设置

| 项 | 设置 |
|---|---|
| 数据 | Cube 10,000 episodes，offset=100 |
| 样本 | 959,500 train / 50,500 val |
| 划分 | episode 级 95/5，seed=42 |
| 标准化 | 只用训练 episode 的帧统计 `mu/sigma` |
| loss | **纯 MSE** |
| epochs | 100（patience=15，epoch 36 早停） |
| best epoch | 21 |
| 训练时间 | 585 s |
| 输出 | `high_pre/runs/high_mlp_mse/best.pt` |

### 2.4 结果

#### 2.4.1 Latent 指标

| 指标 | Progress+MSE | **纯 MSE** | 线性插值 |
|---|---:|---:|---:|
| MSE | 0.3965 | **0.2821** | 0.9923 |
| Cosine | 0.759 | **0.8275** | 0.42 |
| Step norm g1/g2/g3 | 13.43/9.39/8.06 | **13.86/11.85/11.80** | 3.74/3.74/3.74 |

纯 MSE 的分目标结果：

| 指标 | t+25 | t+50 | t+75 |
|---|---:|---:|---:|
| MSE | 0.2815 | 0.3008 | 0.2639 |
| Cosine | 0.8251 | 0.8166 | 0.8408 |

相对 progress+MSE：

- latent MSE 降低 **29%**（0.3965 → 0.2821）；
- cosine 提高 **+0.068**；
- step norm 更接近真实 25 步位移（约 15.9/15.3/14.6）。

#### 2.4.2 解码结果

用同一个 Conv decoder 解码子目标，与原始数据集帧比较：

| 行 | t+25 PSNR | t+50 PSNR | t+75 PSNR |
|---|---:|---:|---:|
| Progress+MSE → Conv | 21.22 | 20.94 | 20.00 |
| **纯 MSE → Conv** | **22.04** | **22.44** | **21.25** |
| GT latent → Conv（上界） | 32.31 | 32.52 | 32.50 |
| 线性插值 → Conv | 18.25 | 19.81 | 18.40 |

纯 MSE 比 progress+MSE 平均提升 **+1.19 dB**，但仍比 decoder 上界低约 10–11 dB，说明高层 latent 预测仍是误差来源之一。

![高层训练曲线](images/high_curves.png)

![高层指标对比](images/high_metrics.png)

![高层预测与线性插值解码对比](images/high_examples.png)

### 2.5 为什么不用 progress loss

真实数据的 progress rate 只有：

```text
d1 < d0 : 64.7%
d2 < d1 : 42.5%
d3 < d2 : 51.9%
```

而 progress+MSE 模型被推到 `96.3/97.1/99.9%`。真实 latent 轨迹并不满足“每一步都更接近目标”的强假设，progress loss 会把预测推离真实子目标，因此最终选用 **纯 MSE**。

---

## 3. 底层规划器：无物理状态 LEAP

### 3.1 LEAP 基本结构

LEAP 由三部分组成：

1. **冻结的 LeWM**：编码器和动作条件 predictor；
2. **动作 proposal**：`π_θ(z_t, z_g) -> 25 步动作`；
3. **L-BFGS 精修**：在冻结 world model 中优化动作，使终端 latent 接近目标。

动作 proposal 输出：

```text
horizon = 5
action_block = 5
plan_len = 25
Cube action_dim = 5
```

即一次输出 5 个 block、每个 block 5 个 primitive actions。

优化目标：

```text
A* = argmin_A || f_LeWM(z_t, A)_{t+25} - z_g ||²
```

其中 `f_LeWM` 是可微的 latent rollout，动作在归一化空间中被投影到合法动作范围。

### 3.2 无物理状态消融

去掉：

- proposal 的 `proprio/observation` context；
- `z -> y` decoder；
- terminal descriptor energy。

保留：

- 冻结 LeWM；
- `z_t, z_g` proposal；
- latent-only energy；
- L-BFGS、projection、receding horizon、动作 scaler；
- goal 图像和动作接口。

运行时对 planner 输入做白名单：

```text
pixels, goal, terminated, truncated, _needs_flush
```

物理状态只用于环境 reset / target 配置，不进入 planner。

| 项 | 完整 LEAP | 无物理状态 |
|---|---:|---:|
| Proposal input_dim | 388 / 440 | **384** |
| Proposal 参数量（Cube） | 815,229 | **786,557** |
| Decoder / terminal | 有 | **无** |
| 规划能量 | `C_latent + 10·E_terminal` | **`C_latent`** |
| Planner 输入 | 视觉 + 物理 | **仅视觉** |

Cube offset=25 的消融结果：

| 方法 | 成功率 | steps/task |
|---|---:|---:|
| 完整 LEAP | 100% (50/50) | 10.76 |
| 无物理 LEAP | **98% (49/50)** | 11.44 |
| 无物理 proposal-only | **100% (50/50)** | 12.20 |
| 5% held-out（proposal-only） | **96% (48/50)** | 14.40 |

说明低层在短距离任务上几乎不依赖物理状态。

### 3.3 为分层规划增加的 latent-start 接口

原 LEAP 从 `pixels` 编码当前状态。分层规划的第 2–4 段需要从预测子目标开始：

```text
stage 1: z_t  -> g1
stage 2: g1  -> g2
stage 3: g2  -> g3
stage 4: g3  -> z_g
```

因此新增：

```python
LatentStartSolver.solve_latents(z_start, z_goal)
```

它保留原 LEAP 的 proposal、L-BFGS、action projection，但直接用 raw latent 作为起点和终点，不需要解码成图像。

四段可以一次 batch 调用：

```python
solve_latents(
    starts=[z_t, g1, g2, g3],
    goals =[g1, g2, g3, z_g],
)
```

---

## 4. 分层规划实验与结果

### 4.1 评测协议

| 项 | 设置 |
|---|---|
| 数据集 | Cube |
| goal offset | **100** |
| 评测任务数 | 100 |
| 起点来源 | 5% held-out episodes（与高层/低层训练划分一致） |
| 起点过滤 | 起点方块距目标 > 0.08 m，避免“1 步成功” |
| 起点 episode 数 | 88 个不同 held-out episode |
| 高层 | 纯 MSE predictor |
| 低层 | 无物理状态 LEAP proposal |
| 每段长度 | 25 actions |
| 子目标阈值 | `||z_current - g_i||_2 < 8.0` |
| miss 处理 | 照常进入下一段，并记录 miss |
| 最终成功 | 环境默认 `terminated` |
| 最大预算 | 100 primitive steps |

### 4.2 评测口径说明

- hierarchical 和 flat 的最大预算都是 **100 步**；
- 两者最终成功都用环境 `terminated`，不用 latent 距离；
- hierarchical 在四段计划耗尽时可能提前停止；flat 在失败时通常会继续执行到 100 步；
- hierarchical 的 latent 阈值只用于“切换子目标”，不用于最终成功。

### 4.3 主结果

| 方法 | 成功率 | steps/task | 成功任务 steps/task |
|---|---:|---:|---:|
| **分层，MSE-only 高层** | **74% (74/100)** | **48.28** | **30.91** |
| 分层，Oracle 真实子目标 | 70% (70/100) | 49.20 | 29.36 |
| flat 无物理 LEAP | 58% (58/100) | 56.85 | **25.60*** |

> \* flat 原始汇总没有保存逐任务 success 标志；58 个成功任务对应 58 个 `<100` 步的 episode，58 个失败任务都恰好 100 步，因此成功任务平均步数为 `mean(episode_steps < 100) = 25.60`。

规划用时：

| 方法 | 总规划时间 | 每任务规划 | 每任务 wall | 粒度 |
|---|---:|---:|---:|---|
| hierarchical | 30.876 s | 0.309 s | 11.247 s | 4 段一次 solver 调用 |
| oracle | 31.717 s | 0.317 s | 11.143 s | 4 段一次 solver 调用 |
| flat no-physical | 21.389 s | 0.214 s | 12.661 s | 2.36 次/任务，每次 100 env |

> hierarchical/oracle 是一次 solver 调用完成四段；当前只记录四段总规划时间，没有单独 stage1–4 计时。

### 4.4 分阶段诊断

#### 子目标到达

| 子目标 | 到达率 | 25 步内 miss | 执行该段任务数 |
|---|---:|---:|---:|
| g1 | 29% | 38% | 100 |
| g2 | 12% | 33% | 67 |
| g3 | 1% | 30% | 44 |

Oracle 子目标：

| 子目标 | 到达率 |
|---|---:|
| g1 | 52% |
| g2 | 17% |
| g3 | 5% |

#### 每段执行步数

| 段 | 全部任务平均 | 实际执行该段的任务平均 |
|---|---:|---:|
| segment 1 | 19.02 | 19.02 |
| segment 2 | 13.28 | 19.82 |
| segment 3 | 8.44 | 19.18 |
| segment 4 | 7.54 | 24.32 |

#### 成功任务在哪个阶段结束

| 结束阶段 | 任务数 |
|---|---:|
| segment 1 | 33 |
| segment 2 | 22 |
| segment 3 | 14 |
| segment 4 | **5** |

成功任务中：

```text
未到达 g1：54
到达 g1：20
```

### 4.5 图像结果

![分层结果汇总](images/hier_summary.png)

成功任务：GT / 高层预测解码 / 实际分层执行：

![成功任务阶段对比](images/hier_success.png)

失败任务：GT / 高层预测 / 分层执行 / Oracle：

![失败任务对比](images/hier_failure.png)

成功任务的多方法对比：

![成功任务多方法](images/hier_method.png)

Oracle 子目标全部到达的样例：

![Oracle 子目标全部到达](images/hier_all_subgoals.png)

> threshold=8 时，主方法没有任务同时到达 g1/g2/g3；Oracle 子目标有 5/100 个任务全部到达。该图用于展示“子目标可达时”的低层行为。

每段逐步 latent 距离：

![每段 latent 距离](images/hier_distances.png)

### 4.6 成功/失败录像（含专家动作对比）

录像目录：

```text
videos/
├── success_task005_ep740_t40.mp4
├── success_task015_ep2974_t12.mp4
├── failure_task001_ep290_t37.mp4
├── failure_task004_ep648_t5.mp4
└── video_manifest.json
```

每个视频的布局：

```text
左上：hierarchical 实际执行帧
右上：专家数据集中同一步的帧
下方：5 维动作曲线
      实线 = hierarchical 执行动作
      虚线 = 专家动作
      红色竖线 = 当前播放步
      灰色竖线 = 阶段切换
```

任务信息：

| 视频 | 结果 | steps | 每段步数 | 子目标到达 |
|---|---|---:|---|---|
| `success_task005_ep740_t40.mp4` | 成功 | 73 | 19/13/25/16 | 1/1/0 |
| `success_task015_ep2974_t12.mp4` | 成功 | 45 | 21/17/7/0 | 1/1/0 |
| `failure_task001_ep290_t37.mp4` | 失败 | 100 | 25/25/25/25 | 0/0/0 |
| `failure_task004_ep648_t5.mp4` | 失败 | 100 | 25/25/25/25 | 0/0/0 |

### 4.6.1 在 segment 1/2/3/4 结束的成功任务

额外录制了每个结束阶段各一个成功任务：

```text
videos_stage_end/
├── success_task075_ep8084_t27.mp4   # 在 segment 1 结束
├── success_task037_ep5339_t14.mp4   # 在 segment 2 结束
├── success_task027_ep3772_t11.mp4   # 在 segment 3 结束
└── success_task005_ep740_t40.mp4    # 在 segment 4 结束
```

| 结束阶段 | 视频 | steps | 每段步数 | 子目标到达 |
|---|---|---:|---|---|
| segment 1 | `success_task075_ep8084_t27.mp4` | 25 | 25/0/0/0 | 0/0/0 |
| segment 2 | `success_task037_ep5339_t14.mp4` | 48 | 23/25/0/0 | 1/0/0 |
| segment 3 | `success_task027_ep3772_t11.mp4` | 50 | 21/18/11/0 | 1/1/0 |
| segment 4 | `success_task005_ep740_t40.mp4` | 73 | 19/13/25/16 | 1/1/0 |

### 4.6.2 flat no-physical LEAP 成功/失败录像

```text
videos_flat/
├── flat_success_task073_ep8045_t39.mp4
├── flat_success_task049_ep6483_t36.mp4
├── flat_failure_task000_ep194_t11.mp4
└── flat_failure_task002_ep372_t15.mp4
```

| 结果 | 文件 | episode | start | steps |
|---|---|---|---:|---:|
| 成功 | `flat_success_task073_ep8045_t39.mp4` | 8045 | 39 | 50 |
| 成功 | `flat_success_task049_ep6483_t36.mp4` | 6483 | 36 | 51 |
| 失败 | `flat_failure_task000_ep194_t11.mp4` | 194 | 11 | 100 |
| 失败 | `flat_failure_task002_ep372_t15.mp4` | 372 | 15 | 100 |

flat 每 25 步重新规划一次，因此视频中只有动作播放头，没有显式阶段边界。

### 4.6.3 Oracle 子目标失败视频

另外生成了 6 个 **Oracle 真实子目标仍失败** 的样例：

```text
videos_oracle_fail/
├── oracle_failure_task001_ep290_t37.mp4
├── oracle_failure_task004_ep648_t5.mp4
├── oracle_failure_task032_ep4567_t32.mp4
├── oracle_failure_task008_ep1626_t0.mp4
├── oracle_failure_task090_ep9078_t9.mp4
└── oracle_failure_task089_ep9000_t39.mp4
```

| 文件 | episode | start | steps | 每段步数 | 子目标到达 |
|---|---|---:|---:|---|---|
| `oracle_failure_task001_ep290_t37.mp4` | 290 | 37 | 83 | 19/14/25/25 | 1/1/0 |
| `oracle_failure_task004_ep648_t5.mp4` | 648 | 5 | 92 | 17/25/25/25 | 1/0/0 |
| `oracle_failure_task032_ep4567_t32.mp4` | 4567 | 32 | 92 | 22/20/25/25 | 1/1/0 |
| `oracle_failure_task008_ep1626_t0.mp4` | 1626 | 0 | 100 | 25/25/25/25 | 0/0/0 |
| `oracle_failure_task090_ep9078_t9.mp4` | 9078 | 9 | 84 | 12/22/25/25 | 1/1/0 |
| `oracle_failure_task089_ep9000_t39.mp4` | 9000 | 39 | 92 | 25/17/25/25 | 0/1/0 |

这些视频用于分析：即使子目标是真实的，四段开环执行仍然会在抓取/接触和最后一段出现失败。

### 4.7 结果解读

1. **分层规划优于 flat**  
   74% vs 58%，提升 16 个百分点；平均步数 48.28 vs 56.85。

2. **高层预测不是唯一瓶颈**  
   Oracle 真实子目标把 g1/g2/g3 到达率从 29/12/1% 提升到 52/17/5%，但最终成功率仍是 70%，低于预测子目标的 74%（在 n=100 的二项噪声内）。说明瓶颈主要在低层四段并行开环执行，而不是“高层 MSE 不够好”。

3. **g3 和最后一段最弱**  
   g3 到达率只有 1%，最后一段结束时的平均 goal latent 距离仍约 18.7。

4. **74% 成功不等于四段全部完成**  
   只有 5 个成功任务真正执行到最后一段；33 个在 segment 1 就结束，22 个在 segment 2，14 个在 segment 3。很多任务在低层执行早期就碰到了环境 goal。

5. **起步样本仍然偏容易**  
   虽然过滤了 0.08 m 内的起点，仍有 33 个任务在 segment 1 就成功；如果要做更严格的“远距离”结论，需要提高起点过滤阈值或选更难的任务。

### 4.8 严格开环下的子目标扰动实验

为测试“四段并行规划”对子目标误差的鲁棒性，对高层预测的 `g1/g2/g3` 加固定 raw latent L2 半径的随机方向扰动，`z_g` 不扰动；四段仍然一次并行规划，执行完全开环。四组实验分别在 4 张 GPU 上并行完成。

| noise radius (L2) | 成功率 | steps/task | 成功任务 steps/task | g1/g2/g3 到达率 | 规划时间 |
|---:|---:|---:|---:|---:|---:|
| 0 | **74%** (74/100) | 48.28 | 30.91 | 29/12/1% | 34.53 s |
| 2 | 71% (71/100) | 51.53 | 33.08 | 28/9/2% | 33.67 s |
| 4 | 64% (64/100) | 55.95 | 31.66 | 16/7/1% | 32.59 s |
| 8 | 47% (47/100) | 64.88 | 25.28 | 0/0/0% | 34.21 s |

![子目标扰动鲁棒性](images/robust_sweep.png)

观察：

- 半径 2 时只下降 3 个百分点，系统对小子目标噪声较稳；
- 半径 4 时下降 10 个百分点，g1 到达率从 29% 降到 16%；
- 半径 8 时下降 27 个百分点，g1/g2/g3 到达率全部归零；
- 半径 8 仍有 47% 成功，主要是环境在早期就判定成功，而不是子目标被真正跟踪；
- 这说明当前四段并行开环规划对子目标误差较敏感，尤其后段。

### 4.9 C/D：latent tube 监控 + 局部修复

实现：执行时比较实际 latent 与规划参考轨迹，连续 2 次超过 `rho=0.4` 的 tube 阈值时触发当前阶段的短程修复；每段最多修复 2 次。

| 实验 | repair horizon | 成功率 | steps/task | trigger rate | repairs/task | repair steps/task | repair 规划时间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 5 | 60% (60/100) | 54.66 | 60% | 2.99 | 14.92 | 189.21 s |
| D | 10 | 63% (63/100) | 54.05 | 60% | 2.85 | 21.44 | 189.28 s |

baseline open-loop：74%，48.28 steps/task。

![C/D local repair](images/repair_sweep.png)

关键观察：

- 监控触发率 60%，但 **40 个未触发任务全部成功**，说明 latent tube 是一个很强的失败预警信号；
- 触发任务的修复效果不好：C 只救回 1 个任务，却让 15 个原本成功的任务失败；D 只救回 1 个，却让 12 个失败；
- 修复后 g2 到达率从 12% 降到 3%/6%，说明短程修复动作破坏了原阶段计划；
- C/D 都低于 open-loop baseline，当前版本的局部修复不可用，但 monitor 本身值得保留。

### 4.10 Oracle 失败阶段单独用 LEAP 重规划

为排查“低层 LEAP 本身是否不会规划”，把 30 个 Oracle 失败任务的每个 25 帧阶段拆开：

```text
z_t = 阶段起点真实 latent
z_g = 阶段终点真实 latent（t+25）
```

在阶段起点重置环境，把目标设置为阶段终点，用无物理状态 LEAP 规划一次 25 步动作并执行。

共 120 个阶段，过滤掉目标方块距离 ≤0.08 m 的退化阶段后，评估 **63 个阶段**：

| 阶段 | n | 成功 | 成功率 |
|---|---:|---:|---:|
| stage 1 | 11 | 8 | 72.7% |
| stage 2 | 26 | 23 | 88.5% |
| stage 3 | 17 | 16 | 94.1% |
| stage 4 | 9 | 9 | 100% |
| **总计** | **63** | **56** | **88.9%** |

单段规划时间：

```text
5.53 s / 63 stages
0.088 s / stage
```

![Oracle 失败阶段单段 LEAP](images/oracle_stage_success.png)

解读：

- 用真实 `z_t,z_g` 单独规划时，LEAP 的 25 帧阶段成功率 **88.9%**；
- stage 3/4 达到 94.1%/100%；
- stage 1 较低（72.7%），说明起步抓取仍有一定难度；
- 但整体说明：**LEAP 单段规划并不差**，全任务失败更可能来自四段串联时的状态漂移、开环执行和接触语义，而不是低层规划器完全不会规划。

---

## 5. 当前局限与下一步

### 5.1 主要问题

当前四段是**独立规划**的：

```text
stage 1 从 z_t 规划到 g1
stage 2 从 g1 规划到 g2
stage 3 从 g2 规划到 g3
stage 4 从 g3 规划到 z_g
```

但实际执行时，stage 2 的真实起点不是理想的 `g1`，而是 stage 1 执行后的状态。误差会逐段累积。

### 5.2 改进方向

1. **四段联合轨迹优化**  
   不独立优化四段，而是从真实 `z_t` 连续 roll out 100 步，在 `t+25/t+50/t+75/t+100` 上加 waypoint loss。仍然一次并行求解，但四段共享同一个动力学 rollout。

2. **并行规划 + 执行期轻量反馈**  
   保留四段并行预规划，在执行时用当前 latent 和参考轨迹的误差做小幅动作修正；不重新规划整个阶段。

3. **鲁棒/管状规划**  
   规划时对起点和模型误差做扰动，优化期望或最坏情况终端代价，仍然四段并行。

4. **子目标可达性约束**  
   对高层预测的 g_i 增加 reachability critic 或投影到数据流形，避免预测出低层不可达的子目标。

5. **proposal 扰动训练 / DAgger**  
   用执行时实际遇到的状态训练 proposal，让低层对偏移更鲁棒。

---

## 6. 结论

- 高层纯 MSE 子目标预测器在 latent MSE、cosine、解码 PSNR 上全面优于 progress+MSE 和线性插值；
- 无物理状态 LEAP 在短距离任务上几乎不损失成功率；
- 四阶段并行分层规划在 Cube offset=100 上达到 **74%**，高于 flat 无物理 LEAP 的 **58%**；
- 但当前结果暴露出核心问题：**四段独立、开环、固定 25 步的并行执行会造成误差累计，子目标到达率偏低**；
- 下一阶段应优先做 **四段联合优化** 或 **并行规划 + 轻量反馈**，在保持“四阶段并行规划”创新点的同时降低误差累计。

---

## 附录：文件与复现

### 高层

```text
high_pre/train_high.py
high_pre/runs/high_mlp_mse/best.pt
high_pre/runs/compare_high/EVAL.md
```

### 低层

```text
experiments/no_physical_state/common.py
experiments/no_physical_state/checkpoints/cube/proposal.pt
experiments/no_physical_state/RESULTS.md
```

### 分层

```text
long_eval/hierarchical.py
long_eval/eval.py
long_eval/make_starts.py
long_eval/README.md
long_eval/results/cube_hier_n100_thr8/REPORT.md
long_eval/results/cube_hier_n100_thr8/metrics.json
long_eval/results/cube_hier_n100_thr8/episodes.csv
long_eval/results/cube_hier_n100_thr8/predictions.npz
long_eval/results/cube_hier_n100_thr8/frames/
```

### 复现命令

```bash
cd /zr/YCB/LEAP
STABLEWM_HOME=/root/.stable-wm MUJOCO_GL=egl \
/opt/conda/envs/splitjepa/bin/python long_eval/eval.py \
  --num-eval 100 --threshold 8 \
  --starts-file long_eval/starts/cube_n100_val5_max100_mindist08.json \
  --output-dir long_eval/results/cube_hier_n100_thr8
```

单元测试：

```bash
/opt/conda/envs/splitjepa/bin/python -m unittest discover -s long_eval/tests -v
```

结果：5 tests OK。
