# long_eval：分层远距离规划（Cube, offset=100）

## 协议

```text
高层：high_pre/runs/high_mlp_mse/best.pt（纯 MSE）
低层：low_level/checkpoints/cube/proposal.pt
起点：5% held-out episodes，offset=100
规划：一次性并行规划 4 段，每段 25 步
      z_t -> g1 -> g2 -> g3 -> z_g
执行：按段顺序执行
      g1/g2/g3 用 ||z_current - g_i|| < 8.0 提前切换
      25 步未到达则照常进入下一段，并记录 miss
      最后一段不用 latent 阈值；成功 = 环境默认 terminated
```

为排除“起点已经成功”的退化样本，起点集额外过滤了：

```text
||block_start - block_goal|| > 0.08 m
```

只从 5% held-out episode 中筛，不使用训练 episode 补点。

## 文件

```text
long_eval/
├── hierarchical.py      # LatentStartSolver + HierarchicalPolicy + 执行循环
├── eval.py              # 高层预测、四段并行规划、评测入口
├── make_starts.py       # offset=100 的 held-out 起点
├── make_report.py       # 汇总图和 REPORT.md
├── make_videos.py       # 成功/失败录像 + 专家动作对比
├── videos/              # 4 个 mp4（2 成功 / 2 失败）
├── starts/
│   ├── cube_n100_val5_max100_mindist08.json
│   └── cube_n100_val5_max100_mindist025.json
├── tests/test_hierarchical.py
└── results/
    ├── cube_hier_n100_thr8/       # 高层预测子目标
    ├── cube_hier_oracle_n100_thr8 # 真实 t+25/50/75 子目标（诊断）
    ├── flat_n100/                 # 无物理 flat LEAP 基线
    ├── robust_sweep/              # 子目标扰动 0/2/4/8
    └── repair_sweep/              # C/D：tube monitor + 5/10-step repair
```

鲁棒扰动实验：

```text
robust_sweep/
├── r0/ r2/ r4/ r8/
├── robust_summary.json
├── robust_summary.csv
├── robust_sweep.png
└── ROBUST_REPORT.md
```

C/D 局部修复实验：

```text
repair_sweep/
├── h5/ h10/
├── repair_summary.json
├── repair_summary.csv
├── repair_sweep.png
└── REPAIR_REPORT.md
```

录像：

```text
videos/
├── success_task005_ep740_t40.mp4
├── success_task015_ep2974_t12.mp4
├── failure_task001_ep290_t37.mp4
├── failure_task004_ep648_t5.mp4
└── video_manifest.json
```

视频布局：左上是 hierarchical 实际执行，右上是专家数据帧，下方是 5 维动作曲线（实线 hierarchical，虚线 expert，红色播放头，灰色阶段边界）。

每个结果目录记录：

```text
metrics.json      完整结果；包含每任务每段记录
episodes.csv      每任务一行
predictions.npz   z_t/z_g、预测/真实子目标、四段动作
REPORT.md         结果、规划用时、图表说明
summary.png       成功率/子目标到达/段步数
examples.png      成功/失败样例
distances.png     每段逐步 latent 距离
figures/
  fig_success_stages_1.png / _2.png   成功任务：GT / 预测解码 / 实际执行
  fig_failure_stages_1.png / _2.png   失败任务：同上
  fig_method_success.png              成功任务：GT / 预测 / hierarchical / oracle
  fig_method_failure.png              失败任务：同上
  fig_failure_compare_1/2/3.png        更多失败任务：GT / 预测 / hierarchical / oracle
  fig_all_subgoals_oracle_1/2/3.png    Oracle 子目标全部到达的样例
  fig_timing.png                      三种方法的规划/wall 用时
  fig_action_steps.png                成功/失败任务的每段动作步数分布
frames/
  task000_start.png
  task000_g1_reached.png / g1_miss.png
  task000_g2_reached.png / g2_miss.png
  task000_g3_reached.png / g3_miss.png
  task000_final_success.png / final_fail.png
```

`episode_records` 中每个任务包含：

```text
stage_steps          每段实际执行动作步数
subgoal_reached      每个预测子目标是否在阈值内到达
subgoal_miss         每段是否 25 步内未到达
reach_steps          到达子目标时的全局动作步
reach_distance       到达时的 latent L2 距离
stage_start_steps    每段开始时的全局步
stage_end_steps      每段结束时的全局步
stage_end_distance   每段结束时的 latent 距离
distances            每段逐步距离
frames               渲染帧路径
```

## 运行

```bash
cd /zr/YCB/LEAP
STABLEWM_HOME=/root/.stable-wm MUJOCO_GL=egl \
/opt/conda/envs/splitjepa/bin/python long_eval/eval.py \
  --num-eval 100 --threshold 8 \
  --starts-file long_eval/starts/cube_n100_val5_max100_mindist08.json \
  --output-dir long_eval/results/cube_hier_n100_thr8
```

Oracle 子目标诊断：

```bash
... long_eval/eval.py --subgoal-source oracle ...
```

Flat 无物理 LEAP 基线：

```bash
... low_level/eval.py \
  --dataset cube --num-eval 100 --goal-offset 100 --eval-budget 100 \
  --starts-file long_eval/starts/cube_n100_val5_max100_mindist08.json \
  --output-dir long_eval/results/flat_n100
```

单元测试：

```bash
/opt/conda/envs/splitjepa/bin/python -m unittest long_eval.tests.test_hierarchical -v
```

## 当前结果（threshold=8）

| 方法 | 成功率 | steps/task | 成功任务 steps/task |
|---|---:|---:|---:|
| 分层（MSE-only 高层） | **74%** (74/100) | 48.28 | **30.91** |
| 分层（Oracle 真实子目标） | 70% (70/100) | 49.20 | 29.36 |
| flat 无物理 LEAP | 58% (58/100) | 56.85 | 25.60* |

> flat 未保存逐任务 success 标志；58 个成功任务对应 58 个 <100 步 episode，失败任务均为 100 步，故成功任务平均步数为 25.60。

规划用时：

| 方法 | 总规划时间 | 每任务规划 | 每任务 wall | 粒度 |
|---|---:|---:|---:|---|
| hierarchical | 30.876 s | 0.309 s | 11.247 s | 4 段一次 batch |
| oracle | 31.717 s | 0.317 s | 11.143 s | 4 段一次 batch |
| flat no-physical | 21.389 s | 0.214 s | 12.661 s | 2.36 次/任务 |

> hierarchical/oracle 当前只有总时间，没有单独的 stage1–4 计时；四段是在一次 solver batch 里完成的。flat 记录每次 solver 调用（每次覆盖 100 env）和每任务摊销。

分层结果：

```text
g1/g2/g3 到达率：29% / 12% / 1%
25 步内 miss：38% / 33% / 30%
每段平均步数：19.0 / 13.3 / 8.4 / 7.5
threshold=8 下主方法没有任务同时到达 g1/g2/g3；Oracle 子目标有 5/100 个任务全部到达，见 fig_all_subgoals_oracle_*。
```

解释：

- 74% 的任务成功，但只有 5 个成功任务真正执行到最后一段；33 个在 segment 1 就结束，22 个在 segment 2，14 个在 segment 3。
- 说明当前协议下很多任务在低层执行早期就碰到了环境 goal；g1/g2/g3 的 latent 到达率不代表最终成功率。
- g3 到达率只有 1%，最后一段平均到 goal 的 latent 距离仍约 18.7；说明高层预测子目标和并行开环执行在最后一段仍明显偏离。
- 阈值 8.0 对 g1/g2 较宽松（到达距离约 7.6–7.7），但对 g3 仍不够。
- Oracle 子目标把 g1/g2/g3 到达率提高到 52%/17%/5%，但成功率仍是 70%（低于预测子目标的 74%，在 n=100 的二项噪声内）。这说明当前瓶颈主要不是“高层预测不够准”，而是**四段并行开环执行 + 25 步固定段长**本身难以精确到达 latent 子目标。
- 后续应优先做阈值敏感性、闭环/重规划、或按实际 latent 速度调整段长；单纯提升高层 MSE 可能收益有限。

## 说明

- 低层 planner 的输入只有 `pixels` / `goal` / `terminated`；物理状态只用于环境 reset / target 配置，不进入 planner。
- 高层输入来自预计算视觉 embedding；低层四段都在 raw latent 空间用无物理 LEAP 优化。
- 每段动作在 raw action 空间保存；`predictions.npz` 可直接复现执行。
