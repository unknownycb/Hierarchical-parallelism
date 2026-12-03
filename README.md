# LEAP hierarchical long-horizon planning

本项目当前只维护 **无物理状态 LEAP + latent 子目标分层规划** 这条主线。

## 目录结构

```text
LEAP/
├── leap/                 # 共享低层核心：LeWM 接口、ActionProposal、solver、数据划分
├── low_level/            # 无物理状态 LEAP：proposal 训练、proposal checkpoint、flat baseline
├── high_pre/             # 高层 latent 子目标预测器（MSE-only）
├── long_eval/            # 四阶段并行分层规划、评估、视频、结果和报告
├── decoder/              # 仅保留可视化用的 Conv decoder 最小集
└── README.md
```

旧的全量 LEAP、offset 矩阵、CEM/GC-IDM/K4、重复目录、旧日志和中间 checkpoint 已移出到：

```text
/zr/YCB/LEAP_archive_20261203/
```

确认工程和实验可跑后，这个 archive 可以删除。

## 当前主链路

```text
z_t, z_g
  -> high_pre: g1, g2, g3
  -> low_level (no physical): 四段 25-step 并行规划
     z_t -> g1 -> g2 -> g3 -> z_g
  -> long_eval: 按段执行 + latent 阈值切换
```

低层固定使用：

```text
low_level/checkpoints/cube/proposal.pt
```

高层使用：

```text
high_pre/runs/high_mlp_mse/best.pt
```

## 常用命令

```bash
cd /zr/YCB/LEAP
/opt/conda/envs/splitjepa/bin/python low_level/train.py --dataset cube
/opt/conda/envs/splitjepa/bin/python high_pre/train_high.py --progress-weight 0 --output-dir /zr/YCB/LEAP/high_pre/runs/high_mlp_mse
STABLEWM_HOME=/root/.stable-wm MUJOCO_GL=egl /opt/conda/envs/splitjepa/bin/python long_eval/eval.py --num-eval 100 --threshold 8 --starts-file long_eval/starts/cube_n100_val5_max100_mindist08.json --output-dir long_eval/results/cube_hier_n100_thr8
```

测试：

```bash
/opt/conda/envs/splitjepa/bin/python -m unittest discover -s long_eval/tests -v
```

## 结果与报告

- `docs/HIERARCHICAL_REPORT.md`
- `long_eval/results/cube_hier_n100_thr8/REPORT.md`
- `long_eval/results/cube_hier_oracle_n100_thr8/`
- `long_eval/results/oracle_fail_stages/`
- `long_eval/results/robust_sweep/`
- `long_eval/results/repair_sweep/`

## 约定

- 后续默认只使用无物理状态 LEAP；
- 物理状态只用于环境 reset / target 配置，不进入 planner；
- 分层规划的主创新是四阶段并行规划；
- `high_pre` 只保留 MSE-only 作为主模型。
