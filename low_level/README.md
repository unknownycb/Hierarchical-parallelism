# Low-level: no-physical-state LEAP

输入只包含视觉 latent：

```text
z_t, z_g
```

不使用 `proprio/observation`、decoder 或 terminal descriptor。

## 文件

```text
low_level/
├── common.py            # no-context dataset + LatentOnlySolver
├── train.py             # 训练 proposal
├── eval.py              # flat no-physical baseline
└── checkpoints/cube/
    └── proposal.pt
```

## Proposal

```text
input_dim = 384
hidden = 512
horizon = 5
action_block = 5
plan_len = 25
```

训练目标来自专家动作块，规划时用冻结 LeWM 上的 L-BFGS 精修 latent 终端能量。

## 说明

- 后续所有低层规划均使用本目录的无物理状态版本；
- 原 offset 矩阵、K4、GC-IDM 和旧结果已移到 archive。
