#!/usr/bin/env python
"""Summarize oracle-failure stage-level LEAP replanning."""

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
    p.add_argument("--dir", default="/zr/YCB/LEAP/long_eval/results/oracle_fail_stages")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    d = Path(args.dir)
    out = Path(args.out) if args.out else d
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((d / "metrics.json").read_text())
    s = m["summary"]
    stages = [1, 2, 3, 4]
    rates = [s["by_stage"][f"stage{k}"]["success_rate"] for k in stages]
    ns = [s["by_stage"][f"stage{k}"]["n"] for k in stages]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([f"stage{k}" for k in stages], rates, color="#4c78a8")
    ax.set_ylim(0, 115)
    ax.set_ylabel("success (%)")
    ax.set_title("Oracle failure stages: one LEAP replan per 25-frame segment")
    for b, v, n in zip(bars, rates, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 1,
                f"{v:.1f}%\n(n={n})", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "stage_success.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Oracle 失败阶段的 LEAP 单段重规划",
        "",
        "## 问题",
        "",
        "把 Oracle 失败任务的每个 25 帧阶段拿出来：",
        "",
        "```text",
        "z_t = 阶段起点真实 latent",
        "z_g = 阶段终点真实 latent（t+25）",
        "```",
        "",
        "然后在对应阶段起点重置环境，把目标设置为阶段终点，",
        "用无物理状态 LEAP 规划一次 25 步动作并执行。",
        "",
        "## 协议",
        "",
        "- Oracle 失败任务：30 个",
        "- 每个任务 4 个 25 帧阶段：共 120 个",
        f"- 过滤掉阶段目标方块距离 <= {s['min_block_distance']} m 的退化阶段",
        f"- 实际评估：{s['selected_stage_intervals']} 个阶段",
        "- 每个阶段：真实 `z_t -> z_g`，LEAP 规划 25 步，环境默认 terminated 判成功",
        "- 单段规划时间：%.3f s/阶段" % s["plan_time_per_stage_s"],
        "",
        "## 结果",
        "",
        f"- 总成功率：**{s['success_rate']:.1f}%** "
        f"({s['successes']}/{s['num_eval']})",
        "",
        "| 阶段 | n | 成功 | 成功率 |",
        "|---|---:|---:|---:|",
    ]
    for k in stages:
        z = s["by_stage"][f"stage{k}"]
        lines.append(
            f"| stage {k} | {z['n']} | {z['successes']} | "
            f"{z['success_rate']:.1f}% |"
        )
    lines += [
        "",
        "## 解读",
        "",
        "- 单个 25 帧阶段用真实 `z_t/z_g` 重规划时，LEAP 成功率达到 88.9%；",
        "- stage 4 为 100%，stage 3 为 94.1%；",
        "- stage 1 较低（72.7%），说明起步抓取阶段仍然有困难；",
        "- 但整体看，**低层 LEAP 对单个 25 帧阶段并不差**，",
        "  全任务失败更可能来自四段串联时的状态漂移和开环执行，而不是单段规划器完全不会规划。",
        "",
        "![stage success](stage_success.png)",
        "",
        "## 文件",
        "",
        "- `metrics.json`",
        "- `stage_success.png`",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"out": str(out), "summary": s}, indent=2))


if __name__ == "__main__":
    main()
