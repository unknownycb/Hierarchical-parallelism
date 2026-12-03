# 鲁棒/管状规划：子目标扰动实验

## 协议

- Cube，offset=100，100 个 5% held-out 起点
- 高层 MSE-only 预测 `g1/g2/g3`
- 对 `g1/g2/g3` 加固定 raw latent L2 半径的随机方向扰动
- `z_g` 不扰动；四段仍然一次并行规划
- 执行严格开环；最终成功 = 环境 `terminated`
- 四个半径在 4 张 GPU 上并行运行

## 结果

| noise radius (L2) | 成功率 | steps/task | g1/g2/g3 到达率 | 规划时间 (s) |
|---:|---:|---:|---:|---:|
| 0 | 74.0% | 48.28 | 29.0/12.0/1.0% | 34.53 |
| 2 | 71.0% | 51.53 | 28.0/9.0/2.0% | 33.67 |
| 4 | 64.0% | 55.95 | 16.0/7.0/1.0% | 32.59 |
| 8 | 47.0% | 64.88 | 0.0/0.0/0.0% | 34.21 |

## 图

![robust sweep](robust_sweep.png)

## 文件

- `robust_summary.json`
- `robust_summary.csv`
- `r0/`, `r2/`, `r4/`, `r8/`：每个实验的完整 metrics、frames、predictions