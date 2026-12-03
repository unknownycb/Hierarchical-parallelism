#!/usr/bin/env python
"""Decode a few validation frames with the full CLS/Conv decoders."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from models import CLSDecoder, ConvDecoder

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"


def build(variant):
    if variant == "cls":
        return CLSDecoder(
            cls_dim=192, hidden_dim=256, depth=4, heads=8,
            dim_head=64, mlp_dim=512, dropout=0.1,
            img_size=224, patch_size=16,
        )
    return ConvDecoder(
        cls_dim=192, base_dim=512, init_size=7,
        img_size=224, ch_mult=(1, 2, 4, 8, 16),
    )


def load_model(variant, path, device):
    model = build(variant).to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/zr/YCB/LEAP/decoder/full")
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    root = Path(args.root)
    out = root / "val_samples"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    split = json.loads((root / "cls/split.json").read_text())
    val_eps = np.asarray(split["val_episodes"], dtype=np.int64)
    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        pick = np.linspace(0, len(val_eps) - 1, args.num_samples).astype(int)
        eps = val_eps[pick]
        rng = np.random.default_rng(args.seed)
        frames = np.array([int(rng.integers(0, ep_len[e])) for e in eps])
        rows = np.array([int(ep_off[e] + fr) for e, fr in zip(eps, frames)])
        pix = np.stack([f["pixels"][r] for r in rows], axis=0)
    emb = np.load(EMB, mmap_mode="r")["embeddings"][rows]

    x = torch.from_numpy(pix).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    y = torch.from_numpy(emb).float()

    cls_model = load_model("cls", root / "cls/best.pt", device)
    conv_model = load_model("conv", root / "conv/best.pt", device)
    with torch.no_grad():
        cls_rec = cls_model(y.to(device)).float().cpu()
        conv_rec = conv_model(y.to(device)).float().cpu()

    def metrics(rec):
        mse = float(F.mse_loss(rec, x, reduction="mean"))
        return mse, 10 * math.log10(4.0 / mse) if mse > 0 else None

    cls_mse, cls_psnr = metrics(cls_rec)
    conv_mse, conv_psnr = metrics(conv_rec)

    # Combined comparison figure: target / CLS / Conv.
    n = len(rows)
    fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 8.2))
    for i in range(n):
        axes[0, i].imshow(((x[i] + 1) / 2).permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"ep {eps[i]}\nf{frames[i]}", fontsize=8)
        axes[1, i].imshow(((cls_rec[i] + 1) / 2).permute(1, 2, 0).numpy())
        axes[2, i].imshow(((conv_rec[i] + 1) / 2).permute(1, 2, 0).numpy())
        for r in range(3):
            axes[r, i].axis("off")
    axes[0, 0].set_ylabel("Target", fontsize=12)
    axes[1, 0].set_ylabel("CLS", fontsize=12)
    axes[2, 0].set_ylabel("Conv", fontsize=12)
    fig.suptitle(
        f"Validation samples | CLS MSE {cls_mse:.5f} ({cls_psnr:.1f} dB) | "
        f"Conv MSE {conv_mse:.5f} ({conv_psnr:.1f} dB)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    t01 = (x + 1) / 2
    c01 = (cls_rec + 1) / 2
    v01 = (conv_rec + 1) / 2
    save_image(t01, out / "targets.png", nrow=n, padding=2)
    save_image(c01, out / "cls.png", nrow=n, padding=2)
    save_image(v01, out / "conv.png", nrow=n, padding=2)

    per = []
    for i in range(n):
        cm = float(F.mse_loss(cls_rec[i], x[i]))
        vm = float(F.mse_loss(conv_rec[i], x[i]))
        per.append({
            "episode": int(eps[i]),
            "frame": int(frames[i]),
            "cls_mse": cm,
            "cls_psnr": 10 * math.log10(4.0 / cm) if cm > 0 else None,
            "conv_mse": vm,
            "conv_psnr": 10 * math.log10(4.0 / vm) if vm > 0 else None,
        })

    report = {
        "num_samples": n,
        "cls_mse": cls_mse,
        "cls_psnr_db": cls_psnr,
        "conv_mse": conv_mse,
        "conv_psnr_db": conv_psnr,
        "per_sample": per,
    }
    (out / "val_decode.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
