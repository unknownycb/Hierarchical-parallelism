#!/usr/bin/env python
"""Summarize C/D tube-monitor + local-repair experiments."""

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
    p.add_argument("--dir", default="/zr/YCB/LEAP/long_eval/results/repair_sweep")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    d = Path(args.dir)
    out = Path(args.out) if args.out else d
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((d / "repair_summary.json").read_text())
    rows.sort(key=lambda x: x["repair_horizon"])

    h = [r["repair_horizon"] for r in rows]
    success = [r["success_rate"] for r in rows]
    steps = [r["steps_per_task"] for r in rows]
    trigger = [r["monitor_trigger_rate"] * 100 for r in rows]
    repairs = [r["monitor_triggers_per_task"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].bar([str(x) for x in h], success, color=["#1f77b4", "#ff7f0e"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("success (%)")
    axes[0].set_title("success")
    for i, v in enumerate(success):
        axes[0].text(i, v + 1, f"{v:.1f}", ha="center")
    axes[1].bar([str(x) for x in h], steps, color=["#1f77b4", "#ff7f0e"])
    axes[1].set_ylabel("steps/task")
    axes[1].set_title("execution steps")
    axes[1].grid(axis="y", alpha=0.3)
    axes[2].bar([str(x) for x in h], trigger, color=["#1f77b4", "#ff7f0e"])
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("tasks with >=1 repair (%)")
    axes[2].set_title("monitor trigger rate")
    for i, (t, r) in enumerate(zip(trigger, repairs)):
        axes[2].text(i, t + 1, f"{t:.0f}%\n{r:.2f}/task", ha="center", fontsize=8)
    for ax in axes:
        ax.set_xlabel("repair horizon")
    fig.suptitle("C/D: latent tube monitor + local repair")
    fig.tight_layout()
    fig.savefig(out / "repair_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# C/D：latent tube 监控 + 局部修复",
        "",
        "## 协议",
        "",
        "- Cube，offset=100，100 个 5% held-out 起点",
        "- 四段并行规划不变",
        "- 执行时监控实际 latent 与参考轨迹的偏差",
        "- `rho=0.4`，连续 2 次超阈值触发",
        "- 每段最多 2 次局部修复",
        "- 成功 = 环境 `terminated`",
        "",
        "| 实验 | repair horizon | 成功率 | steps/task | 成功任务 steps/task | trigger rate | repairs/task | repair steps/task | repair 规划时间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['repair_horizon']} | "
            f"{r['success_rate']:.1f}% | {r['steps_per_task']:.2f} | "
            f"{r['steps_success_only']:.2f} | "
            f"{r['monitor_trigger_rate']*100:.1f}% | "
            f"{r['monitor_triggers_per_task']:.2f} | "
            f"{r['repair_steps_per_task']:.2f} | "
            f"{r['repair_plan_time_s']:.2f} s |"
        )
    lines += [
        "",
        "参考 baseline：open-loop 分层 = 74.0%，48.28 steps/task。",
        "",
        "## 图",
        "",
        "![repair sweep](repair_sweep.png)",
        "",
        "## 文件",
        "",
        "- `repair_summary.json`",
        "- `repair_summary.csv`",
        "- `h5/`, `h10/`：完整 metrics、frames、predictions",
    ]
    (out / "REPAIR_REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"out": str(out), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
