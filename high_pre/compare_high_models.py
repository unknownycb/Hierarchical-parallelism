#!/usr/bin/env python
"""Compare progress+MSE and MSE-only high-level predictors side by side.

Example:
  python compare_high_models.py \
    --dir-a runs/high_mlp --dir-b runs/high_mlp_mse \
    --out runs/compare_high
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
import torch.nn.functional as F
from models import ConvDecoder
from train_high import HighPredictor

ROOT = Path("/zr/YCB/LEAP")
DEC = ROOT / "decoder/full/conv"
H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"


def load_high(run_dir, device):
    ckpt = torch.load(
        run_dir / "best.pt", map_location=device, weights_only=False
    )
    model = HighPredictor(
        latent_dim=int(ckpt["latent_dim"]),
        hidden=int(ckpt["hidden"]),
        n_sub=int(ckpt["n_sub"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_conv(device):
    ckpt = torch.load(
        DEC / "best.pt", map_location=device, weights_only=False
    )
    model = ConvDecoder(
        cls_dim=192, base_dim=512, init_size=7,
        img_size=224, ch_mult=(1, 2, 4, 8, 16),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def decode(model, latents, device, batch=128):
    shape = latents.shape[:-1]
    flat = latents.reshape(-1, latents.shape[-1])
    outs = []
    with torch.no_grad():
        for s in range(0, len(flat), batch):
            outs.append(
                model(flat[s:s + batch].to(device)).float().cpu()
            )
    return torch.cat(outs, dim=0).reshape(*shape, 3, 224, 224)


def predict(model, zt, zg, device, batch=4096):
    outs = []
    with torch.no_grad():
        for s in range(0, len(zt), batch):
            outs.append(
                model(
                    zt[s:s + batch].to(device),
                    zg[s:s + batch].to(device),
                ).float().cpu()
            )
    return torch.cat(outs, dim=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir-a", default=str(ROOT / "high_pre/runs/high_mlp"))
    p.add_argument("--dir-b", default=str(ROOT / "high_pre/runs/high_mlp_mse"))
    p.add_argument("--out", default=str(ROOT / "high_pre/runs/compare_high"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-examples", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    device = torch.device(args.device)
    dir_a, dir_b = Path(args.dir_a), Path(args.dir_b)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split = json.loads((dir_a / "split.json").read_text())
    val_eps = np.asarray(split["val_episodes"], dtype=np.int64)
    stats = np.load(dir_a / "latent_stats.npz")
    mu = torch.from_numpy(stats["mean"])
    sigma = torch.from_numpy(stats["std"])
    emb = np.load(EMB)["embeddings"].astype(np.float32)

    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]

    model_a, ckpt_a = load_high(dir_a, device)
    model_b, ckpt_b = load_high(dir_b, device)
    conv = load_conv(device)

    rng = np.random.default_rng(args.seed)
    ex_idx = np.linspace(0, len(val_eps) - 1, args.num_examples).astype(int)
    ex_eps = val_eps[ex_idx]
    ex_frames = rng.integers(0, 101, size=len(ex_eps))
    rows = np.array(
        [int(ep_off[e]) + int(fr) for e, fr in zip(ex_eps, ex_frames)]
    )

    zt_raw = torch.from_numpy(emb[rows])
    zg_raw = torch.from_numpy(emb[rows + 100])
    zt = (zt_raw - mu) / sigma
    zg = (zg_raw - mu) / sigma

    pred_a = predict(model_a, zt, zg, device)
    pred_b = predict(model_b, zt, zg, device)
    dec_a = (decode(conv, pred_a * sigma + mu, device) + 1) / 2
    dec_b = (decode(conv, pred_b * sigma + mu, device) + 1) / 2

    tgt_raw = torch.stack([
        torch.from_numpy(emb[rows + off]) for off in (25, 50, 75)
    ], dim=1)
    dec_tgt = (decode(conv, tgt_raw, device) + 1) / 2

    with h5py.File(H5, "r") as f:
        gt = torch.stack([
            torch.stack([
                torch.from_numpy(f["pixels"][int(r) + off]) for r in rows
            ]) for off in (25, 50, 75)
        ], dim=1).float().div_(255.0).permute(0, 1, 4, 2, 3)

    # ---- Example grid ----
    rows_data = [
        ("GT frame", gt),
        (f"Progress+MSE (ep {int(ckpt_a['epoch'])+1})", dec_a),
        (f"MSE only (ep {int(ckpt_b['epoch'])+1})", dec_b),
        ("GT latent → Conv", dec_tgt),
    ]
    n = len(ex_eps)
    fig, axes = plt.subplots(4, n * 3, figsize=(2.0 * n * 3, 10))
    for i in range(n):
        for k in range(3):
            col = i * 3 + k
            for r, (_, data) in enumerate(rows_data):
                ax = axes[r, col]
                ax.imshow(data[i, k].permute(1, 2, 0).numpy())
                ax.axis("off")
                if r == 0:
                    ax.set_title(
                        f"ep {int(ex_eps[i])} t={int(ex_frames[i])}\n"
                        f"t+{25*(k+1)}", fontsize=8,
                    )
    for r, (label, _) in enumerate(rows_data):
        axes[r, 0].text(
            -0.08, 0.5, label, transform=axes[r, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=10,
        )
    fig.suptitle(
        "Validation examples (3 tasks): progress+MSE vs MSE-only",
        fontsize=13,
    )
    fig.tight_layout()
    # Draw separators after tight_layout so they align with the final axes.
    for i in (1, 2):
        x = axes[0, i * 3].get_position().x0 - 0.008
        y0 = axes[-1, 0].get_position().y0
        y1 = axes[0, 0].get_position().y1
        fig.add_artist(plt.Line2D(
            [x, x], [y0, y1], transform=fig.transFigure,
            color="black", lw=1.4,
        ))
    fig.savefig(out / "fig_compare_examples.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # ---- Metrics comparison ----
    ma = json.loads((dir_a / "eval/eval_metrics.json").read_text())
    mb = json.loads((dir_b / "eval/eval_metrics.json").read_text())
    ha, hb = ma["high_level"], mb["high_level"]
    pa, pb = ma["pixel"]["pred"], mb["pixel"]["pred"]

    x = np.arange(3)
    w = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].bar(x - w/2, ha["mse_per_subgoal"], w, label="progress+MSE")
    axes[0, 0].bar(x + w/2, hb["mse_per_subgoal"], w, label="MSE only")
    axes[0, 0].set_title("latent MSE")
    axes[0, 1].bar(x - w/2, ha["cosine"], w, label="progress+MSE")
    axes[0, 1].bar(x + w/2, hb["cosine"], w, label="MSE only")
    axes[0, 1].set_title("latent cosine")
    axes[1, 0].bar(x - w/2, ha["step_norm"], w, label="progress+MSE")
    axes[1, 0].bar(x + w/2, hb["step_norm"], w, label="MSE only")
    axes[1, 0].set_title("step norm")
    axes[1, 1].bar(x - w/2, pa["psnr_per_subgoal"], w,
                   label="progress+MSE")
    axes[1, 1].bar(x + w/2, pb["psnr_per_subgoal"], w, label="MSE only")
    axes[1, 1].set_title("pixel PSNR of predicted latent → Conv")
    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.set_xticklabels(["t+25", "t+50", "t+75"])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_compare_metrics.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # ---- Training curves comparison ----
    hist_a = json.loads((dir_a / "history.json").read_text())
    hist_b = json.loads((dir_b / "history.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    ea = np.arange(1, len(hist_a["val_mse"]) + 1)
    eb = np.arange(1, len(hist_b["val_mse"]) + 1)
    axes[0].plot(ea, hist_a["val_mse"], label="progress+MSE")
    axes[0].plot(eb, hist_b["val_mse"], label="MSE only")
    axes[0].set_title("val latent MSE")
    axes[1].plot(ea, hist_a["val_cosine"], label="progress+MSE")
    axes[1].plot(eb, hist_b["val_cosine"], label="MSE only")
    axes[1].set_title("val cosine")
    axes[2].plot(
        ea, np.mean(np.array(hist_a["val_progress_rate"]), axis=1),
        label="progress+MSE",
    )
    axes[2].plot(
        eb, np.mean(np.array(hist_b["val_progress_rate"]), axis=1),
        label="MSE only",
    )
    axes[2].set_title("mean progress rate (diagnostic)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_compare_curves.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    result = {
        "progress_mse": {
            "best_epoch": int(ckpt_a["epoch"]) + 1,
            "high_level": ha,
            "pixel": pa,
        },
        "mse_only": {
            "best_epoch": int(ckpt_b["epoch"]) + 1,
            "high_level": hb,
            "pixel": pb,
        },
        "improvement": {
            "latent_mse": ha["mse"] - hb["mse"],
            "latent_cosine": float(
                np.mean(hb["cosine"]) - np.mean(ha["cosine"])
            ),
            "pixel_psnr_mean": float(np.mean(pb["psnr_per_subgoal"]))
            - float(np.mean(pa["psnr_per_subgoal"])),
        },
    }
    (out / "compare_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
