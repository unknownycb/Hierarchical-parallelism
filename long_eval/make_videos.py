#!/usr/bin/env python
"""Render full hierarchical execution videos vs expert demonstrations.

Each video has:
  top-left  : hierarchical execution (actual env render)
  top-right : expert dataset frame at the same step
  bottom    : per-dimension action traces, hierarchical (solid) vs expert (dashed)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", "/root/.stable-wm")

ROOT = Path("/zr/YCB/LEAP")
EXPDIR = ROOT / "long_eval"
for p in (
    ROOT,
    EXPDIR,
    ROOT / "high_pre",
    ROOT / "low_level",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import cv2
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import stable_worldmodel as swm
from stable_worldmodel import PlanConfig

from hierarchical import HierarchicalPolicy, run_hierarchical
from leap.config import get_spec
from leap.utils import build_img_transform, load_lewm

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
MAIN = ROOT / "long_eval/results/cube_hier_n100_thr8"


def as_uint8(x):
    x = np.asarray(x)
    if x.ndim == 3 and x.shape[0] == 3 and x.shape[-1] != 3:
        x = np.transpose(x, (1, 2, 0))
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 1) * 255
        x = x.astype(np.uint8)
    return x


def make_video(
    path,
    label,
    rec,
    actual_frames,
    actual_actions,
    recorded_stages,
    expert_frames,
    expert_actions,
    n_frames=100,
    fps=10,
    exec_label="hierarchical execution",
):
    fig = plt.figure(figsize=(14, 7.8), dpi=100)
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 2], hspace=0.28, wspace=0.03)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    for ax in (ax_a, ax_e):
        ax.axis("off")

    n_actual = len(actual_frames)
    acts = np.asarray(actual_actions, dtype=np.float32) if len(actual_actions) else np.empty((0, 5))
    ea = np.asarray(expert_actions, dtype=np.float32)[:n_frames]
    T = n_frames
    actual_pad = np.full((T, ea.shape[1]), np.nan, dtype=np.float32)
    actual_pad[: min(len(acts), T)] = acts[:T]
    exp_pad = np.full((T, ea.shape[1]), np.nan, dtype=np.float32)
    exp_pad[: min(len(ea), T)] = ea[:T]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for d in range(ea.shape[1]):
        ax_c.plot(
            np.arange(T), exp_pad[:, d], "--", lw=1.2, color=colors[d], alpha=0.55,
        )
        ax_c.plot(
            np.arange(T), actual_pad[:, d], "-", lw=1.4, color=colors[d],
            label=f"dim{d}" if d == 0 else None,
        )
    ax_c.set_xlim(0, T - 1)
    ax_c.set_xlabel("environment step")
    ax_c.set_ylabel("raw action")
    ax_c.grid(alpha=0.25)
    ax_c.set_title("actions: method (solid) vs expert (dashed), 5 dimensions")
    ax_c.legend(loc="upper right", fontsize=8)
    playhead = ax_c.axvline(0, color="red", lw=1.4, alpha=0.7)

    # stage boundaries
    stages = np.asarray(recorded_stages, dtype=np.int64)
    if len(stages):
        cuts = np.flatnonzero(np.diff(stages) != 0) + 1
        for c in cuts:
            ax_c.axvline(c, color="gray", ls=":", lw=1.0)
            ax_c.text(c + 0.8, ax_c.get_ylim()[1] * 0.92, f"stage{stages[c]+1}", fontsize=7)

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (int(fig.get_figwidth() * fig.dpi), int(fig.get_figheight() * fig.dpi)),
    )
    for t in range(T):
        a = as_uint8(actual_frames[min(t, n_actual - 1)])
        e = as_uint8(expert_frames[min(t, len(expert_frames) - 1)])
        ax_a.clear(); ax_e.clear(); ax_a.axis("off"); ax_e.axis("off")
        ax_a.imshow(a); ax_a.set_title(exec_label, fontsize=11)
        ax_e.imshow(e); ax_e.set_title("expert demonstration", fontsize=11)
        stage = int(stages[t]) if t < len(stages) else -1
        fig.suptitle(
            f"{label} | ep {rec['episode']} start {rec['start']} | "
            f"step {t:03d}/{T} | stage {stage + 1 if stage >= 0 else 'done'} | "
            f"success={rec['success']}",
            fontsize=12,
        )
        playhead.set_xdata([t, t])
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indices", default="5,15,1,4")
    p.add_argument("--out", default=str(MAIN / "videos"))
    p.add_argument("--metrics", default=str(MAIN / "metrics.json"))
    p.add_argument("--predictions", default=str(MAIN / "predictions.npz"))
    p.add_argument(
        "--subgoal-key", default="pred_subgoals",
        help="pred_subgoals for predicted hierarchy, subgoals for oracle",
    )
    p.add_argument("--label-prefix", default="")
    p.add_argument("--exec-label", default="hierarchical execution")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    metrics = json.loads(Path(args.metrics).read_text())
    recs = metrics["episode_records"]
    indices = [int(x) for x in args.indices.split(",") if x.strip()]
    selected = [recs[i] for i in indices]
    pred = np.load(args.predictions)
    rows = pred["rows"][indices]
    plans = pred["actions"][indices]
    if args.subgoal_key not in pred.files:
        raise KeyError(f"{args.subgoal_key} not in {args.predictions}")
    sub = pred[args.subgoal_key][indices]
    zg = pred["z_g"][indices]

    spec = get_spec("cube")
    model = load_lewm(spec.checkpoint, device=str(device))
    model.eval(); model.requires_grad_(False)
    tf = build_img_transform(224)
    dataset = swm.data.HDF5Dataset(spec.dataset_name, keys_to_cache=spec.cache_keys)
    world = swm.World(
        env_name=spec.env_name,
        num_envs=len(indices),
        max_episode_steps=205,
        image_shape=(224, 224),
        **dict(spec.world_kwargs),
    )
    policy = HierarchicalPolicy(
        model=model,
        plans=plans,
        subgoals=sub,
        goal=zg,
        threshold=metrics["protocol"]["threshold"],
        transform={"pixels": tf, "goal": tf},
        device=device,
    )
    result = run_hierarchical(
        world=world,
        policy=policy,
        dataset=dataset,
        episodes=[r["episode"] for r in selected],
        starts=[r["start"] for r in selected],
        goal_offset=100,
        eval_budget=100,
        callables=spec.callables,
        output_dir=out,
        record=True,
    )
    world.close()

    with h5py.File(H5, "r") as f:
        for j, rec in enumerate(selected):
            row = int(rows[j])
            expert_frames = np.stack([
                np.asarray(f["pixels"][row + t]) for t in range(101)
            ])
            expert_actions = np.asarray(f["action"][row:row + 100])
            label = args.label_prefix + (
                "success" if rec["success"] else "failure"
            )
            name = (
                f"{label.replace(' ', '_')}_task{rec['index']:03d}_"
                f"ep{rec['episode']}_t{rec['start']}.mp4"
            )
            make_video(
                out / name,
                label,
                rec,
                result["recorded_frames"][j],
                result["recorded_actions"][j],
                result["recorded_stages"][j],
                expert_frames,
                expert_actions,
                fps=args.fps,
                exec_label=args.exec_label,
            )
            print(f"saved {out / name}")

    (out / "video_manifest.json").write_text(json.dumps({
        "indices": indices,
        "tasks": [
            {
                "index": r["index"],
                "episode": r["episode"],
                "start": r["start"],
                "success": r["success"],
                "steps": r["steps"],
                "stage_steps": r["stage_steps"],
                "subgoal_reached": r["subgoal_reached"],
            }
            for r in selected
        ],
        "fps": args.fps,
        "description": "hierarchical execution vs expert dataset frames/actions",
    }, indent=2))


if __name__ == "__main__":
    main()
