# High-level: latent subgoal predictor

输入：

```text
z_t, z_g
```

输出：

```text
g1 = z_{t+25}
g2 = z_{t+50}
g3 = z_{t+75}
```

当前主模型是 **MSE-only**：

```text
high_pre/runs/high_mlp_mse/best.pt
```

结构：

```text
shared 3-layer MLP trunk (hidden=512)
+ 3 heads
+ anchored residual:
  g_k = z_t + alpha_k (z_g-z_t) + head_k(trunk([z_t,z_g]))
```

训练划分：episode 级 95/5，seed=42。

## 结果

```text
val latent MSE: 0.2821
val cosine:     0.8275
best epoch:     21
```

进度正则（progress+MSE）已作为旧消融移出主链路；当前固定使用纯 MSE。

## 文件

```text
high_pre/
├── train_high.py
├── runs/high_mlp_mse/
│   ├── best.pt
│   ├── history.json
│   ├── latent_stats.npz
│   └── eval/
└── README.md
```
