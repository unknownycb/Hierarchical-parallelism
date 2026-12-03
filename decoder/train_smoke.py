#!/usr/bin/env python
"""Smoke-train a LeWM latent -> 224x224 decoder on 2010 Cube frames.

Two variants:
  cls  : CLSDecoder  (transformer patch decoder, ~3.5M params)
  conv : ConvDecoder (conv upsampling decoder, ~12M params)

Input:  precomputed projector embeddings from cube.npz (192-d)
Target: the same frame's pixels, mapped to [-1, 1]
Loss:   MSE
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import make_grid, save_image

from models import CLSDecoder, ConvDecoder

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"
TOTAL_FRAMES = 2_010_000


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def load_frames(args):
    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        n_ep = len(ep_len)
        rng = np.random.default_rng(args.seed)
        eps = np.sort(rng.choice(
            np.flatnonzero(ep_len >= args.frames_per_episode),
            size=args.episodes, replace=False,
        ))
        idx = np.concatenate([
            np.arange(ep_off[e], ep_off[e] + args.frames_per_episode)
            for e in eps
        ])
        t0 = time.time()
        pix = f["pixels"][idx]          # (N,224,224,3) uint8
        load_pix = time.time() - t0
    t0 = time.time()
    emb = np.load(EMB, mmap_mode="r")["embeddings"][idx]
    load_emb = time.time() - t0
    return eps, idx, torch.from_numpy(emb).float(), pix, load_pix, load_emb


def build_model(variant):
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
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--frames-per-episode", type=int, default=201)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    out = Path(args.output_dir or f"/zr/YCB/LEAP/decoder/smoke/{args.variant}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    eps, idx, emb, pix, load_pix, load_emb = load_frames(args)
    total = len(idx)
    train_n = (args.episodes - 1) * args.frames_per_episode
    val_n = args.frames_per_episode
    print(f"[data] episodes={eps.tolist()} frames={total} "
          f"train={train_n} val={val_n} "
          f"load_pix={load_pix:.2f}s load_emb={load_emb:.2f}s", flush=True)

    x = torch.from_numpy(pix).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    train_ds = TensorDataset(emb[:train_n], x[:train_n])
    val_ds = TensorDataset(emb[train_n:], x[train_n:])
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False
    )

    model = build_model(args.variant).to(device)
    params = sum(p.numel() for p in model.parameters())
    lr = args.lr if args.lr is not None else (
        1e-4 if args.variant == "cls" else 1e-3
    )
    opt = AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    def lr_lambda(ep):
        if ep < args.warmup:
            return (ep + 1) / max(1, args.warmup)
        return 0.5 * (1 + math.cos(
            math.pi * (ep - args.warmup) / max(1, args.epochs - args.warmup)
        ))

    sched = LambdaLR(opt, lr_lambda)
    print(f"[model] {args.variant} params={params:,} lr={lr} "
          f"batch={args.batch_size}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_losses, val_losses = [], []
    train_times, val_times = [], []
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    started = time.time()

    for epoch in range(args.epochs):
        sync(device)
        t0 = time.time()
        model.train()
        total_loss, count = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(xb)
            count += len(xb)
        sync(device)
        t_train = time.time() - t0
        train_loss = total_loss / max(1, count)

        sync(device)
        t0 = time.time()
        model.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                loss = F.mse_loss(model(xb), yb)
                total_loss += float(loss) * len(xb)
                count += len(xb)
        sync(device)
        t_val = time.time() - t0
        val_loss = total_loss / max(1, count)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_times.append(t_train)
        val_times.append(t_val)
        sched.step()

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        print(f"[{args.variant}] epoch {epoch+1:03d}/{args.epochs} "
              f"train={train_loss:.6f} val={val_loss:.6f} "
              f"time={t_train+t_val:.2f}s", flush=True)

    total_time = time.time() - started
    peak_mem = (
        torch.cuda.max_memory_allocated(device) / 1e6
        if device.type == "cuda" else 0.0
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Reconstruction grid: target on top, reconstruction below.
    n_show = min(4, len(val_ds))
    xs = val_ds.tensors[0][:n_show].to(device)
    ys = val_ds.tensors[1][:n_show].to(device)
    with torch.no_grad():
        rec = model(xs)
    grid = make_grid(
        torch.cat([(ys + 1) / 2, (rec + 1) / 2], dim=0),
        nrow=n_show, padding=2,
    )
    save_image(grid, out / "recon.png")

    torch.save({
        "state_dict": model.state_dict(),
        "variant": args.variant,
        "args": vars(args),
    }, out / "best.pt")

    # Full-dataset estimate (compute + simple I/O scaling).
    def mean_excl_first(v):
        return float(np.mean(v[1:])) if len(v) > 1 else float(np.mean(v))

    train_epoch = mean_excl_first(train_times)
    val_epoch = mean_excl_first(val_times)
    per_frame_train = train_epoch / train_n
    per_frame_val = val_epoch / val_n
    full_train = int(0.95 * TOTAL_FRAMES)
    full_val = TOTAL_FRAMES - full_train
    full_epoch_compute = per_frame_train * full_train + per_frame_val * full_val
    full_100_compute_h = full_epoch_compute * 100 / 3600
    project_epochs = 50 if args.variant == "cls" else 10
    full_project_compute_h = full_epoch_compute * project_epochs / 3600

    io_per_frame = (load_pix + load_emb) / total
    full_epoch_io = io_per_frame * (full_train + full_val)
    full_100_io_h = full_epoch_io * 100 / 3600
    full_100_total_h = full_100_compute_h + full_100_io_h

    best_psnr = 10 * math.log10(4.0 / best_val) if best_val > 0 else None
    final_psnr = 10 * math.log10(4.0 / val_losses[-1]) if val_losses[-1] > 0 else None

    metrics = {
        "variant": args.variant,
        "params": int(params),
        "episodes": eps.tolist(),
        "frames_total": total,
        "train_frames": train_n,
        "val_frames": val_n,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "device": str(device),
        "load_pix_s": load_pix,
        "load_emb_s": load_emb,
        "epoch_time_mean_s": float(np.mean(
            [a + b for a, b in zip(train_times, val_times)]
        )),
        "epoch_time_mean_excl_first_s": float(
            np.mean([a + b for a, b in zip(train_times, val_times)][1:])
        ),
        "total_train_time_s": total_time,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "best_val_psnr_db": best_psnr,
        "final_val_mse": val_losses[-1],
        "final_val_psnr_db": final_psnr,
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_epoch_time_s": train_times,
        "val_epoch_time_s": val_times,
        "peak_gpu_mem_mb": peak_mem,
        "full_estimate": {
            "full_train_frames": full_train,
            "full_val_frames": full_val,
            "full_epoch_compute_s": full_epoch_compute,
            "full_100_epochs_compute_h": full_100_compute_h,
            "project_default_epochs": project_epochs,
            "full_project_epochs_compute_h": full_project_compute_h,
            "io_per_frame_s": io_per_frame,
            "full_epoch_io_s": full_epoch_io,
            "full_100_epochs_io_h": full_100_io_h,
            "full_100_epochs_total_h": full_100_total_h,
            "note": (
                "compute uses smoke per-frame time; I/O scales the 2010-frame "
                "load linearly and is likely pessimistic for sequential full reads"
            ),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps({
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_epoch_time_s": train_times,
        "val_epoch_time_s": val_times,
    }, indent=2))
    print(json.dumps({
        "variant": args.variant,
        "params": params,
        "best_val_mse": best_val,
        "best_val_psnr_db": best_psnr,
        "epoch_time_mean_s": metrics["epoch_time_mean_s"],
        "full_100_compute_h": full_100_compute_h,
        "full_100_io_h": full_100_io_h,
        "full_100_total_h": full_100_total_h,
        "peak_gpu_mem_mb": peak_mem,
    }, indent=2), flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
