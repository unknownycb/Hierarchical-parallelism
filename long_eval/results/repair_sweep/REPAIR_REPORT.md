# C/D：latent tube 监控 + 局部修复

## 协议

- Cube，offset=100，100 个 5% held-out 起点
- 四段并行规划不变
- 执行时监控实际 latent 与参考轨迹的偏差
- `rho=0.4`，连续 2 次超阈值触发
- 每段最多 2 次局部修复
- 成功 = 环境 `terminated`

| 实验 | repair horizon | 成功率 | steps/task | 成功任务 steps/task | trigger rate | repairs/task | repair steps/task | repair 规划时间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hierarchical_no_physical_mse_high_noise_r0_repair_h5 | 5 | 60.0% | 54.66 | 26.35 | 60.0% | 2.99 | 14.92 | 189.21 s |
| hierarchical_no_physical_mse_high_noise_r0_repair_h10 | 10 | 63.0% | 54.05 | 28.70 | 60.0% | 2.85 | 21.44 | 189.28 s |

参考 baseline：open-loop 分层 = 74.0%，48.28 steps/task。

## 图

![repair sweep](repair_sweep.png)

## 文件

- `repair_summary.json`
- `repair_summary.csv`
- `h5/`, `h10/`：完整 metrics、frames、predictions