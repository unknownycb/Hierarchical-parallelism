# 分层远距离规划评估

## 协议

- 数据集：cube，offset=100，budget=100
- 起点：5% held-out episodes；过滤起点方块-目标距离 <= 0.08 m
- 高层：MSE-only predictor（ep 21）
- 低层：无物理状态 LEAP proposal；四段并行预规划，每段 25 步
- 子目标阈值：8.0 raw latent L2；未到达则照常进入下一段
- 最终成功：环境默认 terminated 判定

## 结果

- 成功率：**74.0%** (74/100)
- 平均执行步数：**48.28**；成功任务平均 **30.91**
- 规划时间：30.88 s（0.309 s/task）
- 总 wall：1124.7 s

### 规划用时

| 方法 | 总规划时间 (s) | 每任务规划 (s) | 每任务 wall (s) | 规划粒度 |
|---|---:|---:|---:|---|
| hierarchical | 30.876 | 0.309 | 11.247 | 4 段一次 batch |
| oracle | 31.717 | 0.317 | 11.143 | 4 段一次 batch |
| flat no-physical | 21.389 | 0.214 | 12.661 | 2.36 次/任务，每次 batch 100 env |

> hierarchical/oracle 的四段是在**一次 solver batch** 中完成的，因此当前记录的是总时间，没有单独的 stage1/stage2/stage3/stage4 计时；flat 记录的是每次 solver 调用和每任务摊销。

### 子目标到达/未到达

| 子目标 | 到达率 | 25步内未到达 | 执行该段任务数 |
|---|---:|---:|---:|
| g1 | 29.0% | 38.0% | 100 |
| g2 | 12.0% | 33.0% | 67 |
| g3 | 1.0% | 30.0% | 44 |

### 每段执行步数

| 段 | 平均步数（全部） | 平均步数（执行该段） |
|---|---:|---:|
| 1 | 19.02 | 19.02 |
| 2 | 13.28 | 19.82 |
| 3 | 8.44 | 19.18 |
| 4 | 7.54 | 24.32 |

### 成功任务在哪个阶段结束

- 在 segment 1 结束：33
- 在 segment 2 结束：22
- 在 segment 3 结束：14
- 在 segment 4 结束：5

- 成功但未到达 g1：54
- 成功且到达 g1：20

## 基线

- 无物理状态 flat LEAP（每 25 步重规划到真实 goal）：**58.0%**，56.85 steps/task
- Oracle 子目标（真实 t+25/50/75 latent）：**70.0%**，49.20 steps/task；g1/g2/g3 到达率 52.0/17.0/5.0%

## 图

![summary](summary.png)

![success cases 1](figures/fig_success_stages_1.png)

![success cases 2](figures/fig_success_stages_2.png)

![failure cases 1](figures/fig_failure_stages_1.png)

![failure cases 2](figures/fig_failure_stages_2.png)

![method success](figures/fig_method_success.png)

![method failure](figures/fig_method_failure.png)

![timing](figures/fig_timing.png)

![action steps](figures/fig_action_steps.png)

![failure compare 1](figures/fig_failure_compare_1.png)

![failure compare 2](figures/fig_failure_compare_2.png)

![failure compare 3](figures/fig_failure_compare_3.png)

![all subgoals oracle 1](figures/fig_all_subgoals_oracle_1.png)

![all subgoals oracle 2](figures/fig_all_subgoals_oracle_2.png)

![all subgoals oracle 3](figures/fig_all_subgoals_oracle_3.png)

![distances](distances.png)

> `fig_all_subgoals_oracle_*` 用的是 **Oracle 真实 t+25/50/75 子目标**：主方法在 threshold=8 下没有任务能同时到达 g1/g2/g3；Oracle 子目标有 5/100 个任务全部到达，用来展示低层在子目标可达时的行为。

## 数据文件

- `metrics.json`：完整嵌套结果
- `episodes.csv`：每任务汇总
- `predictions.npz`：z_t/z_g、预测/真实子目标、四段动作
- `frames/`：每个任务 start、到达子目标、未到达、final 渲染帧
