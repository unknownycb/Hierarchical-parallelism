#!/usr/bin/env python
"""Evaluate the high-level subgoal predictor and decode predictions with ConvDecoder.

Produces:
  eval/eval_metrics.json
  eval/fig_training_curves.png
  eval/fig_examples_1.png / fig_examples_2.png
  eval/fig_sequence.png
  eval/fig_metrics.png
"""

from __future__ import annotations

import argparse
import json
import math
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
HIGH = ROOT / "high_pre/runs/high_mlp"
DEC = ROOT / "decoder/full/conv"
H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"


def load_high(device):
    ckpt = torch.load(HIGH / "best.pt", map_location=device, weights_only=False)
    model = HighPredictor(
        latent_dim=int(ckpt["latent_dim"]),
        hidden=int(ckpt["hidden"]),
        n_sub=int(ckpt["n_sub"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_conv(device):
    ckpt = torch.load(DEC / "best.pt", map_location=device, weights_only=False)
    model = ConvDecoder(
        cls_dim=192, base_dim=512, init_size=7,
        img_size=224, ch_mult=(1, 2, 4, 8, 16),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def rows_for(eps, ep_off, ep_len, max_offset=100):
    out = []
    for e in eps:
        n = int(ep_len[e]) - max_offset
        if n > 0:
            out.append(ep_off[e] + np.arange(n))
    return np.concatenate(out)


def predict(model, zt, zg, device, batch=4096):
    outs = []
    with torch.no_grad():
        for s in range(0, len(zt), batch):
            outs.append(model(
                zt[s:s + batch].to(device), zg[s:s + batch].to(device)
            ).float().cpu())
    return torch.cat(outs, dim=0)


def decode(model, latents, device, batch=128):
    # latents: (..., 192) raw
    shape = latents.shape[:-1]
    flat = latents.reshape(-1, latents.shape[-1])
    outs = []
    with torch.no_grad():
        for s in range(0, len(flat), batch):
            outs.append(model(flat[s:s + batch].to(device)).float().cpu())
    return torch.cat(outs, dim=0).reshape(*shape, 3, 224, 224)


def latent_metrics(pred, tgt, zt, zg, alpha):
    mse = float(F.mse_loss(pred, tgt))
    per = ((pred - tgt) ** 2).mean(dim=(0, 2)).tolist()
    cos = [
        float(F.cosine_similarity(pred[:, k], tgt[:, k], dim=-1).mean())
        for k in range(3)
    ]
    d0 = torch.norm(zt - zg, dim=-1)
    ds = [d0] + [torch.norm(pred[:, k] - zg, dim=-1) for k in range(3)]
    rates = [
        float((ds[k + 1] < ds[k]).float().mean()) for k in range(3)
    ]
    step = [
        float(torch.norm(pred[:, k] - (zt if k == 0 else pred[:, k - 1]),
                         dim=-1).mean())
        for k in range(3)
    ]
    return {
        "mse": mse,
        "mse_per_subgoal": per,
        "cosine": cos,
        "progress_rate": rates,
        "step_norm": step,
    }


def psnr(mse):
    return 10 * math.log10(1.0 / mse) if mse > 0 else None


def main():
    global HIGH
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pixel-samples", type=int, default=100)
    p.add_argument("--num-examples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--high-dir", default=str(HIGH),
        help="run directory containing best.pt/split.json/history.json",
    )
    args = p.parse_args()
    device = torch.device(args.device)
    HIGH = Path(args.high_dir)

    out = HIGH / "eval"
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((HIGH / "split.json").read_text())
    val_eps = np.asarray(split["val_episodes"], dtype=np.int64)
    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]

    emb = np.load(EMB)["embeddings"].astype(np.float32)
    stats = np.load(HIGH / "latent_stats.npz")
    mu, sigma = stats["mean"], stats["std"]

    high, ckpt = load_high(device)
    conv = load_conv(device)

    # ---- Full validation latent metrics ----
    rows = rows_for(val_eps, ep_off, ep_len, 100)
    zt_raw = torch.from_numpy(emb[rows])
    zg_raw = torch.from_numpy(emb[rows + 100])
    tgt_raw = torch.stack([
        torch.from_numpy(emb[rows + 25]),
        torch.from_numpy(emb[rows + 50]),
        torch.from_numpy(emb[rows + 75]),
    ], dim=1)
    mu_t = torch.from_numpy(mu)
    sg_t = torch.from_numpy(sigma)
    zt = (zt_raw - mu_t) / sg_t
    zg = (zg_raw - mu_t) / sg_t
    tgt = (tgt_raw - mu_t) / sg_t

    pred = predict(high, zt, zg, device)
    alpha = torch.tensor([0.25, 0.5, 0.75])
    linear = zt[:, None, :] + alpha[None, :, None] * (
        zg - zt
    )[:, None, :]

    model_metrics = latent_metrics(pred, tgt, zt, zg, alpha)
    linear_metrics = latent_metrics(linear, tgt, zt, zg, alpha)

    # ---- Pixel metrics on a subset ----
    rng = np.random.default_rng(args.seed)
    n_pix = min(args.pixel_samples, len(rows))
    pix_sel = rng.choice(len(rows), size=n_pix, replace=False)
    pix_rows = rows[pix_sel]
    pix_zt_raw = torch.from_numpy(emb[pix_rows])
    pix_zg_raw = torch.from_numpy(emb[pix_rows + 100])
    pix_zt = (pix_zt_raw - mu_t) / sg_t
    pix_zg = (pix_zg_raw - mu_t) / sg_t
    pix_pred = predict(high, pix_zt, pix_zg, device)
    pix_pred_raw = pix_pred * sg_t + mu_t
    pix_tgt_raw = torch.stack([
        torch.from_numpy(emb[pix_rows + 25]),
        torch.from_numpy(emb[pix_rows + 50]),
        torch.from_numpy(emb[pix_rows + 75]),
    ], dim=1)
    pix_linear_raw = pix_zt_raw[:, None, :] + alpha[None, :, None] * (
        pix_zg_raw - pix_zt_raw
    )[:, None, :]

    with h5py.File(H5, "r") as f:
        gt = torch.stack([
            torch.from_numpy(np.stack([
                f["pixels"][int(r) + off] for r in pix_rows
            ])) for off in (25, 50, 75)
        ], dim=1).float().div_(255.0).permute(0, 1, 4, 2, 3)

    dec_pred = (decode(conv, pix_pred_raw, device) + 1) / 2
    dec_tgt = (decode(conv, pix_tgt_raw, device) + 1) / 2
    dec_lin = (decode(conv, pix_linear_raw, device) + 1) / 2

    pixel = {}
    for name, dec in [("pred", dec_pred), ("target", dec_tgt), ("linear", dec_lin)]:
        ms = [float(F.mse_loss(dec[:, k], gt[:, k])) for k in range(3)]
        pixel[name] = {
            "mse_per_subgoal": ms,
            "psnr_per_subgoal": [psnr(m) for m in ms],
            "mse": float(np.mean(ms)),
        }

    # ---- Example images ----
    ex_idx = np.linspace(0, len(val_eps) - 1, args.num_examples).astype(int)
    ex_eps = val_eps[ex_idx]
    ex_frames = rng.integers(0, 101, size=len(ex_eps))
    ex_rows = np.array([int(ep_off[e]) + int(fr) for e, fr in zip(ex_eps, ex_frames)])

    ex_zt_raw = torch.from_numpy(emb[ex_rows])
    ex_zg_raw = torch.from_numpy(emb[ex_rows + 100])
    ex_zt = (ex_zt_raw - mu_t) / sg_t
    ex_zg = (ex_zg_raw - mu_t) / sg_t
    ex_pred = predict(high, ex_zt, ex_zg, device)
    ex_pred_raw = ex_pred * sg_t + mu_t
    ex_tgt_raw = torch.stack([
        torch.from_numpy(emb[ex_rows + off]) for off in (25, 50, 75)
    ], dim=1)
    ex_lin_raw = ex_zt_raw[:, None, :] + alpha[None, :, None] * (
        ex_zg_raw - ex_zt_raw
    )[:, None, :]

    with h5py.File(H5, "r") as f:
        ex_gt = torch.stack([
            torch.stack([
                torch.from_numpy(f["pixels"][int(r) + off]) for r in ex_rows
            ]) for off in (25, 50, 75)
        ], dim=1).float().div_(255.0).permute(0, 1, 4, 2, 3)

    ex_dec_pred = (decode(conv, ex_pred_raw, device) + 1) / 2
    ex_dec_tgt = (decode(conv, ex_tgt_raw, device) + 1) / 2
    ex_dec_lin = (decode(conv, ex_lin_raw, device) + 1) / 2

    def plot_examples(sel, name, title):
        n = len(sel)
        fig, axes = plt.subplots(4, n * 3, figsize=(3.0 * n * 3, 12))
        rows_data = [
            ("GT frame", ex_gt),
            ("Predicted → Conv", ex_dec_pred),
            ("GT latent → Conv", ex_dec_tgt),
            ("Linear → Conv", ex_dec_lin),
        ]
        for i, idx in enumerate(sel):
            for k in range(3):
                col = i * 3 + k
                for r, (label, data) in enumerate(rows_data):
                    ax = axes[r, col]
                    ax.imshow(data[idx, k].permute(1, 2, 0).numpy())
                    ax.axis("off")
                    if r == 0:
                        ax.set_title(
                            f"ep {int(ex_eps[idx])} t={int(ex_frames[idx])}\n"
                            f"t+{25*(k+1)}", fontsize=8,
                        )
                axes[0, col].text(
                    0.5, -0.18, f"subgoal {k+1}", transform=axes[0, col].transAxes,
                    ha="center", va="top", fontsize=9,
                )
        for r, (label, _) in enumerate(rows_data):
            axes[r, 0].text(
                -0.08, 0.5, label, transform=axes[r, 0].transAxes,
                rotation=90, va="center", ha="center", fontsize=11,
            )
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(out / name, dpi=250, bbox_inches="tight")
        plt.close(fig)

    plot_examples(
        range(0, min(4, len(ex_eps))), "fig_examples_1.png",
        "Validation subgoal prediction — examples 1–4",
    )
    plot_examples(
        range(4, min(8, len(ex_eps))), "fig_examples_2.png",
        "Validation subgoal prediction — examples 5–8",
    )

    # ---- Full sequence figure (2 examples) ----
    fig, axes = plt.subplots(2, 10, figsize=(24, 7))
    for i in range(2):
        idx = i * 3
        # GT sequence t, +25, +50, +75, +100
        with h5py.File(H5, "r") as f:
            gt_seq = [
                torch.from_numpy(f["pixels"][int(ex_rows[idx]) + off])
                for off in (0, 25, 50, 75, 100)
            ]
        gt_seq = torch.stack(gt_seq).float().div_(255.0)
        for j in range(5):
            axes[0, j + i * 5].imshow(gt_seq[j].numpy())
            axes[0, j + i * 5].axis("off")
            axes[0, j + i * 5].set_title(
                f"t+{0 if j==0 else 25*j}", fontsize=9
            )
        # decoded sequence: endpoints from GT latents, middle from predictions
        seq_lat = torch.stack([
            ex_tgt_raw[idx, 0] if False else ex_zt_raw[idx],
            ex_pred_raw[idx, 0],
            ex_pred_raw[idx, 1],
            ex_pred_raw[idx, 2],
            ex_zg_raw[idx],
        ])
        dec_seq = (decode(conv, seq_lat, device) + 1) / 2
        for j in range(5):
            axes[1, j + i * 5].imshow(dec_seq[j].permute(1, 2, 0).numpy())
            axes[1, j + i * 5].axis("off")
        axes[1, i * 5].set_ylabel("Decoded", fontsize=11)
    fig.suptitle(
        "Full sequence: GT (top) vs decoded (bottom; middle = predicted subgoals)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_sequence.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # ---- Training curves ----
    hist = json.loads((HIGH / "history.json").read_text())
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(epochs, hist["train_loss"], label="train")
    axes[0, 0].plot(epochs, hist["val_loss"], label="val")
    axes[0, 0].set_title("total loss")
    axes[0, 0].legend()
    axes[0, 1].plot(epochs, hist["val_mse"], color="C2")
    axes[0, 1].set_title("val latent MSE")
    axes[1, 0].plot(epochs, hist["val_cosine"], color="C3")
    axes[1, 0].set_title("val cosine")
    pr = np.array(hist["val_progress_rate"])
    for k in range(3):
        axes[1, 1].plot(epochs, pr[:, k], label=f"g{k+1}")
    axes[1, 1].set_title("progress rate")
    axes[1, 1].legend()
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out / "fig_training_curves.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # ---- Metrics bar chart ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(3)
    w = 0.35
    axes[0].bar(x - w/2, model_metrics["mse_per_subgoal"], w, label="model")
    axes[0].bar(x + w/2, linear_metrics["mse_per_subgoal"], w, label="linear")
    axes[0].set_title("latent MSE")
    axes[0].legend()
    axes[1].bar(x - w/2, model_metrics["cosine"], w, label="model")
    axes[1].bar(x + w/2, linear_metrics["cosine"], w, label="linear")
    axes[1].set_title("latent cosine")
    axes[1].legend()
    for j, (name, label) in enumerate([
        ("pred", "pred→Conv"), ("target", "GT→Conv"), ("linear", "linear→Conv")
    ]):
        axes[2].bar(x + (j - 1) * 0.26, pixel[name]["psnr_per_subgoal"], 0.25, label=label)
    axes[2].set_title("pixel PSNR (dB)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["t+25", "t+50", "t+75"])
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_metrics.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    result = {
        "high_level": model_metrics,
        "linear_baseline": linear_metrics,
        "pixel": pixel,
        "pixel_samples": int(n_pix),
        "val_samples": int(len(rows)),
        "best_epoch": int(ckpt["epoch"]),
        "train_summary": json.loads((HIGH / "train_summary.json").read_text())["best_val_loss"],
    }
    (out / "eval_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
