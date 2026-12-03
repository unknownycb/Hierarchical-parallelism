#!/usr/bin/env python
"""Compute MSE / PSNR / SSIM for the smoke decoder checkpoints on the val episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["cls", "conv"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--frames-per-episode", type=int, default=201)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device(args.device)
    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        rng = np.random.default_rng(args.seed)
        eps = np.sort(rng.choice(
            np.flatnonzero(ep_len >= args.frames_per_episode),
            size=args.episodes, replace=False,
        ))
        val_ep = int(eps[-1])
        start = int(ep_off[val_ep])
        idx = np.arange(start, start + args.frames_per_episode)
        pix = f["pixels"][idx]
    emb = np.load(EMB, mmap_mode="r")["embeddings"][idx]

    x = torch.from_numpy(pix).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    emb = torch.from_numpy(emb).float()

    model = build(args.variant).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mse, ssims = 0.0, []
    with torch.no_grad():
        for s in range(0, len(x), 32):
            xb = x[s:s + 32].to(device)
            yb = emb[s:s + 32].to(device)
            pred = model(yb)
            mse += float(F.mse_loss(pred, xb, reduction="sum"))
            ssims.append(float(ssim(
                (pred + 1) / 2, (xb + 1) / 2, data_range=1.0
            )))
    n = len(x)
    mse = mse / (n * 3 * 224 * 224)
    psnr = 10 * np.log10(4.0 / mse) if mse > 0 else None
    out = {
        "variant": args.variant,
        "val_episode": val_ep,
        "frames": n,
        "mse": mse,
        "psnr_db": psnr,
        "ssim_mean_batch": float(np.mean(ssims)),
        "checkpoint": args.checkpoint,
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
