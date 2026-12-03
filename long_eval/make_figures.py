#!/usr/bin/env python
"""Rich qualitative figures for long-horizon hierarchical evaluation.

Figures:
  fig_success_stages.png   4 successes: GT / predicted subgoals decoded / executed stages
  fig_failure_stages.png   4 failures: same layout
  fig_method_success.png   GT vs predicted vs hierarchical execution vs oracle execution
  fig_method_failure.png   same for a failure
  fig_timing.png           planning time comparison
  fig_action_steps.png     per-segment action-count distributions by success/failure
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/zr/YCB/LEAP/decoder")
sys.path.insert(0, "/zr/YCB/LEAP/high_pre")

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from models import ConvDecoder

ROOT = Path("/zr/YCB/LEAP")
H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
DEC = ROOT / "decoder/full/conv/best.pt"
MAIN = ROOT / "long_eval/results/cube_hier_n100_thr8"
ORACLE = ROOT / "long_eval/results/cube_hier_oracle_n100_thr8"
FLAT = ROOT / "long_eval/results/flat_n100"


def load(path):
    return json.loads(Path(path).read_text())


def load_conv(device):
    ckpt = torch.load(DEC, map_location=device, weights_only=False)
    model = ConvDecoder(
        cls_dim=192, base_dim=512, init_size=7,
        img_size=224, ch_mult=(1, 2, 4, 8, 16),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def decode(model, latents, device, batch=32):
    shape = latents.shape[:-1]
    flat = latents.reshape(-1, latents.shape[-1])
    outs = []
    with torch.no_grad():
        for s in range(0, len(flat), batch):
            x = torch.as_tensor(flat[s:s + batch], dtype=torch.float32, device=device)
            outs.append(((model(x) + 1) / 2).cpu())
    return torch.cat(outs).reshape(*shape, 3, 224, 224).numpy()


def img(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 1) * 255
        arr = arr.astype(np.uint8)
    return arr


def load_image(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return np.asarray(Image.open(p))


def stage_frame(rec, key, final=False):
    """Pick the executed frame for a stage, falling back to final."""
    if key in rec["frames"]:
        return rec["frames"][key], "reached"
    miss = key.replace("_reached", "_miss")
    if miss in rec["frames"]:
        return rec["frames"][miss], "miss"
    if final:
        return rec["frames"].get("final"), "final"
    return None, "not run"


def find_rec(metrics, episode, start):
    for r in metrics["episode_records"]:
        if int(r["episode"]) == int(episode) and int(r["start"]) == int(start):
            return r
    return None


def gt_frames(pred_path, indices):
    data = np.load(pred_path)
    rows = data["rows"][indices]
    out = []
    with h5py.File(H5, "r") as f:
        for r in rows:
            out.append(np.stack([
                np.asarray(f["pixels"][int(r) + off]) for off in (0, 25, 50, 75, 100)
            ]))
    return np.stack(out)


def draw_stage_figure(recs, gt, decoded, out_path, title):
    cols = ["start", "g1", "g2", "g3", "goal"]
    n = len(recs)
    fig, axes = plt.subplots(3 * n, 5, figsize=(16, 2.8 * 3 * n))
    if 3 * n == 1:
        axes = axes[None, :]
    for e, rec in enumerate(recs):
        base = 3 * e
        i = rec["index"]
        for c in range(5):
            axes[base, c].imshow(img(gt[e, c]))
            axes[base, c].axis("off")
            axes[base, c].set_title(cols[c], fontsize=11)
        axes[base, 0].text(
            -0.10, 0.5, "GT dataset", transform=axes[base, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=11,
        )
        for c in range(5):
            axes[base + 1, c].imshow(img(decoded[e, c]))
            axes[base + 1, c].axis("off")
        axes[base + 1, 0].text(
            -0.10, 0.5, "pred latent\n→ Conv", transform=axes[base + 1, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=11,
        )
        for c in range(5):
            ax = axes[base + 2, c]
            if c == 0:
                path, status = rec["frames"].get("start"), "start"
            elif c == 4:
                path, status = rec["frames"].get("final"), "final"
            else:
                path, status = stage_frame(rec, f"g{c}_reached")
            im = load_image(path)
            if im is not None:
                ax.imshow(img(im))
            else:
                ax.text(0.5, 0.5, "no frame", ha="center", va="center")
            ax.axis("off")
            if 1 <= c <= 3:
                ax.text(
                    0.02, 0.02,
                    f"{status}  n={rec['stage_steps'][c-1]}",
                    transform=ax.transAxes, fontsize=8, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, pad=1),
                )
        axes[base + 2, 0].text(
            -0.10, 0.5, "hierarchical\nexecution",
            transform=axes[base + 2, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=11,
        )
        axes[base, 0].text(
            0.0, 1.12,
            f"ep {rec['episode']} t={rec['start']} | success={rec['success']} "
            f"| steps={rec['steps']} | reach="
            f"{''.join('1' if x else '0' for x in rec['subgoal_reached'])}",
            transform=axes[base, 0].transAxes, fontsize=9, va="bottom",
        )
    fig.suptitle(title, fontsize=14, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def draw_method_figure(rec_h, rec_o, gt, decoded, out_path, title):
    cols = ["start", "g1", "g2", "g3", "goal"]
    fig, axes = plt.subplots(4, 5, figsize=(16, 12))
    for c in range(5):
        axes[0, c].imshow(img(gt[c]))
        axes[0, c].axis("off")
        axes[0, c].set_title(cols[c], fontsize=11)
    axes[0, 0].text(
        -0.10, 0.5, "GT dataset", transform=axes[0, 0].transAxes,
        rotation=90, va="center", ha="center", fontsize=12,
    )
    for c in range(5):
        axes[1, c].imshow(img(decoded[c]))
        axes[1, c].axis("off")
    axes[1, 0].text(
        -0.10, 0.5, "pred latent\n→ Conv", transform=axes[1, 0].transAxes,
        rotation=90, va="center", ha="center", fontsize=12,
    )
    for row, rec, label in [
        (2, rec_h, "hierarchical\nexecution"),
        (3, rec_o, "oracle\nexecution"),
    ]:
        for c in range(5):
            ax = axes[row, c]
            if c == 0:
                path, status = rec["frames"].get("start"), "start"
            elif c == 4:
                path, status = rec["frames"].get("final"), "final"
            else:
                path, status = stage_frame(rec, f"g{c}_reached")
            im = load_image(path)
            if im is not None:
                ax.imshow(img(im))
            else:
                ax.text(0.5, 0.5, "no frame", ha="center", va="center")
            ax.axis("off")
            if 1 <= c <= 3:
                ax.text(
                    0.02, 0.02, f"{status} n={rec['stage_steps'][c-1]}",
                    transform=ax.transAxes, fontsize=7, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, pad=1),
                )
        axes[row, 0].text(
            -0.10, 0.5, label, transform=axes[row, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=12,
        )
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_timing(main, oracle, flat, out_path):
    n = main["summary"]["num_eval"]
    names = ["hierarchical", "oracle", "flat no-physical"]
    plan_total = [
        main["summary"]["plan_time_s"],
        oracle["summary"]["plan_time_s"],
        flat["plan_time_per_task_s"] * n,
    ]
    plan_task = [
        main["summary"]["plan_time_per_task_s"],
        oracle["summary"]["plan_time_per_task_s"],
        flat["plan_time_per_task_s"],
    ]
    wall_task = [
        main["summary"]["wall_s"] / n,
        oracle["summary"]["wall_s"] / n,
        flat["wall_per_task_s"],
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    for ax, vals, title, ylabel in [
        (axes[0], plan_total, "total planning time", "seconds"),
        (axes[1], plan_task, "planning time / task", "seconds"),
        (axes[2], wall_task, "wall time / task", "seconds"),
    ]:
        bars = ax.bar(names, vals, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelrotation=15)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8,
            )
    fig.suptitle(
        "Planning / execution time (flat: per solver call covers 100 envs)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_action_steps(main, out_path):
    recs = main["episode_records"]
    success = np.asarray([r["success"] for r in recs])
    steps = np.asarray([r["stage_steps"] for r in recs])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, mask, label in [
        (axes[0], success, "successful"),
        (axes[1], ~success, "failed"),
    ]:
        data = []
        labels = []
        for k in range(4):
            x = steps[mask, k]
            x = x[x > 0]
            data.append(x)
            labels.append(f"seg{k+1}\n(n={len(x)})")
        if data:
            ax.boxplot(data, tick_labels=labels)
        ax.set_title(f"{label} tasks: actions per segment")
        ax.set_ylabel("actions")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(MAIN / "figures"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    main_m = load(MAIN / "metrics.json")
    oracle_m = load(ORACLE / "metrics.json")
    flat_m = load(FLAT / "metrics.json")
    recs = main_m["episode_records"]
    pred = np.load(MAIN / "predictions.npz")
    rows = pred["rows"]
    pred_sub = (
        pred["pred_subgoals"] if "pred_subgoals" in pred.files
        else pred["subgoals"]
    )
    z_t, z_g = pred["z_t"], pred["z_g"]

    conv = load_conv(device)
    # For each main task, decode z_t, g1,g2,g3,z_g.
    latents = np.concatenate([
        z_t[:, None, :], pred_sub, z_g[:, None, :]
    ], axis=1)  # (N,5,D)
    decoded = decode(conv, latents, device)
    gt = gt_frames(MAIN / "predictions.npz", np.arange(len(recs)))

    succ = [r for r in recs if r["success"] and r["subgoal_reached"][0]
            and r["subgoal_reached"][1]]
    fail = [r for r in recs if (not r["success"]) and all(r["subgoal_miss"])]
    succ = succ[:4]
    fail = fail[:4]

    for start, tag in ((0, "1"), (2, "2")):
        part = succ[start:start + 2]
        if part:
            draw_stage_figure(
                part, gt[[r["index"] for r in part]], decoded[[r["index"] for r in part]],
                out / f"fig_success_stages_{tag}.png",
                "Success cases: GT dataset / predicted latent decoded / hierarchical execution",
            )
        part = fail[start:start + 2]
        if part:
            draw_stage_figure(
                part, gt[[r["index"] for r in part]], decoded[[r["index"] for r in part]],
                out / f"fig_failure_stages_{tag}.png",
                "Failure cases: GT dataset / predicted latent decoded / hierarchical execution",
            )

    # Pick two cases that also have oracle records.
    success_compare = [succ[2]] if len(succ) > 2 else succ[:1]
    for tag, chosen in [("success", success_compare), ("failure", fail[:1])]:
        if not chosen:
            continue
        h = chosen[0]
        o = find_rec(oracle_m, h["episode"], h["start"])
        if o is None:
            continue
        draw_method_figure(
            h, o,
            gt[h["index"]], decoded[h["index"]],
            out / f"fig_method_{tag}.png",
            f"{tag.capitalize()} case: GT / predicted / hierarchical / oracle",
        )

    draw_timing(main_m, oracle_m, flat_m, out / "fig_timing.png")
    draw_action_steps(main_m, out / "fig_action_steps.png")
    print(json.dumps({"out": str(out), "n_success_examples": len(succ),
                      "n_failure_examples": len(fail)}, indent=2))


if __name__ == "__main__":
    main()
