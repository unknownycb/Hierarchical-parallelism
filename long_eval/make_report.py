#!/usr/bin/env python
"""Summarize and visualize hierarchical long-horizon evaluation results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load(path):
    return json.loads(Path(path).read_text())


def choose_examples(recs):
    succ = [r for r in recs if r["success"]]
    all3 = [r for r in succ if all(r["subgoal_reached"])]
    g12 = [r for r in succ if r["subgoal_reached"][0] and r["subgoal_reached"][1]]
    early = [r for r in succ if not r["subgoal_reached"][0]]
    fail = [r for r in recs if not r["success"]]
    picked = []
    for group in (all3, g12, early, fail):
        for r in group:
            if r not in picked:
                picked.append(r)
                break
    for r in succ + recs:
        if len(picked) >= 4:
            break
        if r not in picked:
            picked.append(r)
    return picked[:4]


def draw_examples(main, out):
    recs = main["episode_records"]
    picks = choose_examples(recs)
    fig, axes = plt.subplots(len(picks), 5, figsize=(13, 2.8 * len(picks)))
    if len(picks) == 1:
        axes = axes[None, :]
    cols = ["start", "g1", "g2", "g3", "final"]
    for row, rec in enumerate(picks):
        for col, name in enumerate(cols):
            ax = axes[row, col]
            key = name if name == "start" else (
                "final" if name == "final" else f"{name}_reached"
            )
            if name in ("g1", "g2", "g3") and key not in rec["frames"]:
                key = f"{name}_miss"
            path = rec["frames"].get(key) or rec["frames"].get("final")
            if path and Path(path).exists():
                ax.imshow(np.asarray(Image.open(path)))
            else:
                ax.text(0.5, 0.5, "no frame", ha="center", va="center")
            ax.axis("off")
            if row == 0:
                ax.set_title(name, fontsize=10)
        label = (
            f"ep {rec['episode']} t={rec['start']}\n"
            f"success={rec['success']} steps={rec['steps']}\n"
            f"reach={''.join('1' if x else '0' for x in rec['subgoal_reached'])}"
        )
        axes[row, 0].text(
            -0.08, 0.5, label, transform=axes[row, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=7,
        )
    fig.suptitle("Hierarchical execution examples: start / g1 / g2 / g3 / final")
    fig.tight_layout()
    path = out / "examples.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_summary(main, flat, oracle, out):
    s = main["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    methods = ["hierarchical"]
    vals = [s["success_rate"]]
    if flat is not None:
        methods.append("flat no-physical")
        vals.append(flat["success_rate"])
    if oracle is not None:
        methods.append("oracle subgoals")
        vals.append(oracle["summary"]["success_rate"])
    axes[0].bar(methods, vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"][:len(vals)])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("success (%)")
    axes[0].set_title("success rate")
    for i, v in enumerate(vals):
        axes[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)

    x = np.arange(3)
    w = 0.36
    axes[1].bar(x - w/2, s["subgoal_reach_rate"], w, label="reached")
    axes[1].bar(x + w/2, s["subgoal_miss_rate"], w, label="missed after 25")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["g1", "g2", "g3"])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("subgoal outcome (all tasks)")
    axes[1].legend(fontsize=8)

    means = s["stage_steps_mean"]
    axes[2].bar(np.arange(4), means, color="#4c78a8")
    axes[2].set_xticks(np.arange(4))
    axes[2].set_xticklabels(["seg1", "seg2", "seg3", "seg4"])
    axes[2].set_ylabel("actions")
    axes[2].set_title("mean executed actions per segment")
    for i, v in enumerate(means):
        axes[2].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out / "summary.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_distances(main, out):
    recs = main["episode_records"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for stage in range(4):
        lines = []
        for r in recs:
            d = r["distances"][stage]
            if d:
                lines.append(np.asarray(d, dtype=float))
        ax = axes[stage]
        if lines:
            maxlen = max(len(x) for x in lines)
            mat = np.full((len(lines), maxlen), np.nan)
            for i, x in enumerate(lines):
                mat[i, :len(x)] = x
            mean = np.nanmean(mat, axis=0)
            lo = np.nanpercentile(mat, 25, axis=0)
            hi = np.nanpercentile(mat, 75, axis=0)
            t = np.arange(maxlen)
            ax.plot(t, mean, color="#1f77b4", label="mean")
            ax.fill_between(t, lo, hi, color="#1f77b4", alpha=0.2, label="IQR")
        if stage < 3:
            ax.axhline(main["protocol"]["threshold"], color="red", ls="--",
                       label=f"threshold={main['protocol']['threshold']}")
        ax.set_title(["segment 1", "segment 2", "segment 3", "segment 4"][stage])
        ax.set_xlabel("action within segment")
        ax.set_ylabel("distance to target latent")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Latent distance at each segment step (tasks that executed it)")
    fig.tight_layout()
    path = out / "distances.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(main, flat, oracle, out, paths):
    s = main["summary"]
    recs = main["episode_records"]
    succ = [r for r in recs if r["success"]]
    stage_steps = np.asarray([r["stage_steps"] for r in recs], dtype=np.int64)
    reached = np.asarray([r["subgoal_reached"] for r in recs], dtype=bool)
    missed = np.asarray([r["subgoal_miss"] for r in recs], dtype=bool)
    executed = stage_steps > 0
    s.setdefault("stage_executed_count", executed.sum(axis=0).astype(int).tolist())
    s.setdefault(
        "stage_steps_when_executed",
        [
            float(stage_steps[executed[:, k], k].mean())
            if executed[:, k].any() else None
            for k in range(4)
        ],
    )
    s.setdefault(
        "success_without_g1",
        int(np.sum(np.asarray([r["success"] for r in recs]) & ~reached[:, 0])),
    )
    s.setdefault(
        "success_after_g1",
        int(np.sum(np.asarray([r["success"] for r in recs]) & reached[:, 0])),
    )
    last = np.bincount(
        [max([i for i, x in enumerate(r["stage_steps"]) if x > 0] or [0])
         for r in succ], minlength=4,
    )
    lines = [
        "# 分层远距离规划评估",
        "",
        "## 协议",
        "",
        f"- 数据集：{main['dataset']}，offset={main['protocol']['goal_offset']}，budget={main['protocol']['eval_budget']}",
        f"- 起点：5% held-out episodes；过滤起点方块-目标距离 <= "
        f"{main['protocol'].get('start_filter', {}).get('min_block_goal_distance', 'unknown')} m",
        f"- 高层：MSE-only predictor（ep {main['models']['high_best_epoch']}）",
        f"- 低层：无物理状态 LEAP proposal；四段并行预规划，每段 25 步",
        f"- 子目标阈值：{main['protocol']['threshold']} raw latent L2；"
        "未到达则照常进入下一段",
        "- 最终成功：环境默认 terminated 判定",
        "",
        "## 结果",
        "",
        f"- 成功率：**{s['success_rate']:.1f}%** ({s['successes']}/{s['num_eval']})",
        f"- 平均执行步数：**{s['steps_per_task']:.2f}**；成功任务平均 **{s['steps_success_only']:.2f}**",
        f"- 规划时间：{s['plan_time_s']:.2f} s（{s['plan_time_per_task_s']:.3f} s/task）",
        f"- 总 wall：{s['wall_s']:.1f} s",
        "",
        "### 规划用时",
        "",
        "| 方法 | 总规划时间 (s) | 每任务规划 (s) | 每任务 wall (s) | 规划粒度 |",
        "|---|---:|---:|---:|---|",
        f"| hierarchical | {s['plan_time_s']:.3f} | {s['plan_time_per_task_s']:.3f} | {s['wall_s']/s['num_eval']:.3f} | 4 段一次 batch |",
    ]
    if oracle is not None:
        os0 = oracle["summary"]
        lines.append(
            f"| oracle | {os0['plan_time_s']:.3f} | "
            f"{os0['plan_time_per_task_s']:.3f} | "
            f"{os0['wall_s']/s['num_eval']:.3f} | 4 段一次 batch |"
        )
    if flat is not None:
        lines.append(
            f"| flat no-physical | "
            f"{flat['plan_time_per_task_s']*s['num_eval']:.3f} | "
            f"{flat['plan_time_per_task_s']:.3f} | "
            f"{flat['wall_per_task_s']:.3f} | "
            f"{flat['plans_per_task']:.2f} 次/任务，每次 batch 100 env |"
        )
    lines += [
        "",
        "> hierarchical/oracle 的四段是在**一次 solver batch** 中完成的，因此当前记录的是总时间，没有单独的 stage1/stage2/stage3/stage4 计时；flat 记录的是每次 solver 调用和每任务摊销。",
        "",
        "### 子目标到达/未到达",
        "",
        "| 子目标 | 到达率 | 25步内未到达 | 执行该段任务数 |",
        "|---|---:|---:|---:|",
    ]
    for k in range(3):
        lines.append(
            f"| g{k+1} | {s['subgoal_reach_rate'][k]*100:.1f}% | "
            f"{s['subgoal_miss_rate'][k]*100:.1f}% | "
            f"{s['stage_executed_count'][k]} |"
        )
    lines += [
        "",
        "### 每段执行步数",
        "",
        "| 段 | 平均步数（全部） | 平均步数（执行该段） |",
        "|---|---:|---:|",
    ]
    for k in range(4):
        w = s["stage_steps_when_executed"][k]
        lines.append(
            f"| {k+1} | {s['stage_steps_mean'][k]:.2f} | "
            f"{'—' if w is None else f'{w:.2f}'} |"
        )
    lines += [
        "",
        "### 成功任务在哪个阶段结束",
        "",
        f"- 在 segment 1 结束：{int(last[0])}",
        f"- 在 segment 2 结束：{int(last[1])}",
        f"- 在 segment 3 结束：{int(last[2])}",
        f"- 在 segment 4 结束：{int(last[3])}",
        "",
        f"- 成功但未到达 g1：{s['success_without_g1']}",
        f"- 成功且到达 g1：{s['success_after_g1']}",
        "",
    ]
    if flat is not None:
        lines += [
            "## 基线",
            "",
            f"- 无物理状态 flat LEAP（每 25 步重规划到真实 goal）："
            f"**{flat['success_rate']:.1f}%**，"
            f"{flat['steps_per_task']:.2f} steps/task",
        ]
    if oracle is not None:
        os_ = oracle["summary"]
        lines += [
            f"- Oracle 子目标（真实 t+25/50/75 latent）："
            f"**{os_['success_rate']:.1f}%**，"
            f"{os_['steps_per_task']:.2f} steps/task；"
            f"g1/g2/g3 到达率 "
            f"{os_['subgoal_reach_rate'][0]*100:.1f}/"
            f"{os_['subgoal_reach_rate'][1]*100:.1f}/"
            f"{os_['subgoal_reach_rate'][2]*100:.1f}%",
        ]
    lines += [
        "",
        "## 图",
        "",
        f"![summary]({paths['summary'].name})",
        "",
        f"![examples]({paths['examples'].name})",
        "",
        f"![distances]({paths['distances'].name})",
        "",
        "## 数据文件",
        "",
        "- `metrics.json`：完整嵌套结果",
        "- `episodes.csv`：每任务汇总",
        "- `predictions.npz`：z_t/z_g、预测/真实子目标、四段动作",
        "- `frames/`：每个任务 start、到达子目标、未到达、final 渲染帧",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", required=True)
    p.add_argument("--flat", default=None)
    p.add_argument("--oracle", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    main = load(args.main)
    flat = load(args.flat) if args.flat else None
    oracle = load(args.oracle) if args.oracle else None
    paths = {
        "summary": draw_summary(main, flat, oracle, out),
        "examples": draw_examples(main, out),
        "distances": draw_distances(main, out),
    }
    write_report(main, flat, oracle, out, paths)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
