#!/usr/bin/env python
"""Summarize the four robust subgoal-perturbation experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="/zr/YCB/LEAP/long_eval/results/robust_sweep")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    d = Path(args.dir)
    out = Path(args.out) if args.out else d
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((d / "robust_summary.json").read_text())
    rows.sort(key=lambda x: x["radius"])
    radii = [r["radius"] for r in rows]
    success = [r["success_rate"] for r in rows]
    steps = [r["steps_per_task"] for r in rows]
    reach = np.asarray([
        [r["subgoal_reach_g1"], r["subgoal_reach_g2"], r["subgoal_reach_g3"]]
        for r in rows
    ], dtype=float) * 100

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(radii, success, marker="o", color="#1f77b4")
    axes[0].set_xlabel("subgoal noise radius (raw latent L2)")
    axes[0].set_ylabel("success (%)")
    axes[0].set_title("success vs perturbation")
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(0, 100)
    for x, y in zip(radii, success):
        axes[0].text(x, y + 1, f"{y:.0f}", ha="center", fontsize=8)

    axes[1].plot(radii, steps, marker="o", color="#ff7f0e")
    axes[1].set_xlabel("subgoal noise radius")
    axes[1].set_ylabel("steps/task")
    axes[1].set_title("execution steps")
    axes[1].grid(alpha=0.3)

    for k, label in enumerate(["g1", "g2", "g3"]):
        axes[2].plot(radii, reach[:, k], marker="o", label=label)
    axes[2].set_xlabel("subgoal noise radius")
    axes[2].set_ylabel("reach (%)")
    axes[2].set_title("subgoal reach rate")
    axes[2].set_ylim(0, 100)
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    fig.suptitle("Strict open-loop subgoal perturbation sweep (4 GPUs)")
    fig.tight_layout()
    fig.savefig(out / "robust_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# 鲁棒/管状规划：子目标扰动实验",
        "",
        "## 协议",
        "",
        "- Cube，offset=100，100 个 5% held-out 起点",
        "- 高层 MSE-only 预测 `g1/g2/g3`",
        "- 对 `g1/g2/g3` 加固定 raw latent L2 半径的随机方向扰动",
        "- `z_g` 不扰动；四段仍然一次并行规划",
        "- 执行严格开环；最终成功 = 环境 `terminated`",
        "- 四个半径在 4 张 GPU 上并行运行",
        "",
        "## 结果",
        "",
        "| noise radius (L2) | 成功率 | steps/task | g1/g2/g3 到达率 | 规划时间 (s) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['radius']:g} | {r['success_rate']:.1f}% | "
            f"{r['steps_per_task']:.2f} | "
            f"{r['subgoal_reach_g1']*100:.1f}/"
            f"{r['subgoal_reach_g2']*100:.1f}/"
            f"{r['subgoal_reach_g3']*100:.1f}% | "
            f"{r['plan_time_s']:.2f} |"
        )
    lines += [
        "",
        "## 图",
        "",
        "![robust sweep](robust_sweep.png)",
        "",
        "## 文件",
        "",
        "- `robust_summary.json`",
        "- `robust_summary.csv`",
        "- `r0/`, `r2/`, `r4/`, `r8/`：每个实验的完整 metrics、frames、predictions",
    ]
    (out / "ROBUST_REPORT.md").write_text("\n".join(lines))
    print(json.dumps({
        "out": str(out),
        "figure": str(out / "robust_sweep.png"),
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
