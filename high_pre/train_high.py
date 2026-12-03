#!/usr/bin/env python
"""Train a high-level subgoal predictor on Cube.

Input : z_t, z_g (192 + 192)
Output: z_g1, z_g2, z_g3 at t+25, t+50, t+75
Target: dataset latents at those frames (offset 100 task)
Model : shared MLP trunk + 3 heads + anchored residual
Loss  : MSE + progress_weight * progress hinge (default 0.1)
Split : episode-level 95/5, seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"


def episode_split(n_episodes, val_fraction, seed):
    rng = np.random.default_rng(seed)
    eps = np.arange(n_episodes)
    rng.shuffle(eps)
    n_val = max(1, int(round(n_episodes * val_fraction)))
    val = np.sort(eps[:n_val])
    train = np.sort(eps[n_val:])
    return train, val


def rows_for_episodes(eps, ep_off, ep_len, max_offset):
    out = []
    for e in eps:
        n = int(ep_len[e]) - max_offset
        if n > 0:
            out.append(ep_off[e] + np.arange(n))
    return np.concatenate(out)


class HighPredictor(torch.nn.Module):
    def __init__(self, latent_dim=192, hidden=512, n_sub=3, dropout=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_sub = n_sub
        self.register_buffer(
            "alpha", torch.tensor(
                [(k + 1) / (n_sub + 1) for k in range(n_sub)],
                dtype=torch.float32,
            )
        )
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(2 * latent_dim, hidden),
            torch.nn.LayerNorm(hidden),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden),
            torch.nn.LayerNorm(hidden),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden),
            torch.nn.LayerNorm(hidden),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout),
        )
        self.heads = torch.nn.ModuleList([
            torch.nn.Linear(hidden, latent_dim) for _ in range(n_sub)
        ])
        for head in self.heads:
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)

    def forward(self, z_t, z_g):
        h = self.trunk(torch.cat([z_t, z_g], dim=-1))
        preds = []
        for k, head in enumerate(self.heads):
            base = z_t + self.alpha[k] * (z_g - z_t)
            preds.append(base + head(h))
        return torch.stack(preds, dim=1)   # (B, 3, D)


def progress_loss(z_t, z_g, pred):
    d0 = torch.norm(z_t - z_g, dim=-1)
    ds = [d0]
    for k in range(pred.shape[1]):
        ds.append(torch.norm(pred[:, k] - z_g, dim=-1))
    margin = 0.05 * d0.detach()
    loss = 0.0
    for k in range(1, len(ds)):
        loss = loss + F.relu(ds[k] - ds[k - 1] + margin)
    return loss.mean(), ds


def evaluate(model, loader, device, progress_weight=0.1):
    model.eval()
    total, count = 0.0, 0
    mse_sum, prog_sum = 0.0, 0.0
    cos_sum, cos_n = 0.0, 0
    prog_hits = [0, 0, 0]
    step_sum, step_n = 0.0, 0
    mse_sq = torch.zeros(3, dtype=torch.float64)
    mse_n = 0
    with torch.no_grad():
        for zt, zg, tgt in loader:
            zt = zt.to(device)
            zg = zg.to(device)
            tgt = tgt.to(device)
            pred = model(zt, zg)
            mse = F.mse_loss(pred, tgt)
            prog, ds = progress_loss(zt, zg, pred)
            loss = mse + progress_weight * prog
            total += float(loss) * len(zt)
            count += len(zt)
            mse_sum += float(mse) * len(zt)
            prog_sum += float(prog) * len(zt)
            mse_n += len(zt) * pred.shape[-1]
            for k in range(3):
                cos_sum += float(F.cosine_similarity(
                    pred[:, k], tgt[:, k], dim=-1
                ).sum())
                cos_n += len(zt)
                mse_sq[k] += float(F.mse_loss(
                    pred[:, k], tgt[:, k], reduction="sum"
                ))
                if k == 0:
                    prog_hits[k] += int((ds[1] < ds[0]).sum())
                else:
                    prog_hits[k] += int((ds[k + 1] < ds[k]).sum())
            for k in range(3):
                prev = zt if k == 0 else pred[:, k - 1]
                step_sum += float(torch.norm(pred[:, k] - prev, dim=-1).sum())
                step_n += len(zt)
    return {
        "loss": total / count,
        "mse": mse_sum / count,
        "progress": prog_sum / count,
        "cosine": cos_sum / max(1, cos_n),
        "progress_rate": [h / count for h in prog_hits],
        "step_norm": step_sum / max(1, step_n),
        "mse_per_subgoal": (mse_sq / max(1, mse_n)).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--progress-weight", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", default="/zr/YCB/LEAP/high_pre/runs/high_mlp")
    args = p.parse_args()

    dev = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
    n_ep = len(ep_len)
    train_eps, val_eps = episode_split(n_ep, args.val_fraction, args.seed)
    (out / "split.json").write_text(json.dumps({
        "n_episodes": int(n_ep),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "train_episodes": train_eps.tolist(),
        "val_episodes": val_eps.tolist(),
    }, indent=2))

    emb = np.load(EMB)["embeddings"].astype(np.float32)

    # Train-only standardization over all frames of training episodes.
    train_frame_rows = rows_for_episodes(train_eps, ep_off, ep_len, 0)
    stats_src = emb[train_frame_rows]
    mu = stats_src.mean(axis=0)
    sigma = stats_src.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    np.savez(out / "latent_stats.npz", mean=mu, std=sigma)
    del stats_src, train_frame_rows

    def build(eps):
        rows = rows_for_episodes(eps, ep_off, ep_len, 100)
        zt = (emb[rows] - mu) / sigma
        zg = (emb[rows + 100] - mu) / sigma
        g1 = (emb[rows + 25] - mu) / sigma
        g2 = (emb[rows + 50] - mu) / sigma
        g3 = (emb[rows + 75] - mu) / sigma
        tgt = np.stack([g1, g2, g3], axis=1)  # (N,3,D)
        return (
            torch.from_numpy(zt), torch.from_numpy(zg),
            torch.from_numpy(tgt), rows
        )

    zt_tr, zg_tr, tgt_tr, rows_tr = build(train_eps)
    zt_va, zg_va, tgt_va, rows_va = build(val_eps)
    print(f"[data] train={len(zt_tr)} val={len(zt_va)} "
          f"episodes={len(train_eps)}/{len(val_eps)} "
          f"latent={emb.shape[1]}", flush=True)

    train_ds = TensorDataset(zt_tr, zg_tr, tgt_tr)
    val_ds = TensorDataset(zt_va, zg_va, tgt_va)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        drop_last=False, pin_memory=True,
    )

    model = HighPredictor(
        latent_dim=emb.shape[1], hidden=args.hidden,
        n_sub=3, dropout=args.dropout,
    ).to(dev)
    params = sum(p.numel() for p in model.parameters())
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep):
        if ep < args.warmup:
            return (ep + 1) / max(1, args.warmup)
        return 0.5 * (1 + math.cos(
            math.pi * (ep - args.warmup) / max(1, args.epochs - args.warmup)
        ))

    sched = LambdaLR(opt, lr_lambda)
    print(f"[model] params={params:,} hidden={args.hidden} "
          f"epochs={args.epochs} batch={args.batch_size}", flush=True)

    best = float("inf")
    best_epoch = -1
    stale = 0
    history = {
        "train_loss": [], "val_loss": [], "val_mse": [],
        "val_progress": [], "val_cosine": [],
        "val_progress_rate": [], "val_step_norm": [],
        "val_mse_per_subgoal": [], "epoch_time_s": [],
    }
    started = time.time()

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        total, count = 0.0, 0
        for zt, zg, tgt in train_loader:
            zt = zt.to(dev, non_blocking=True)
            zg = zg.to(dev, non_blocking=True)
            tgt = tgt.to(dev, non_blocking=True)
            pred = model(zt, zg)
            mse = F.mse_loss(pred, tgt)
            prog, _ = progress_loss(zt, zg, pred)
            loss = mse + args.progress_weight * prog
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(zt)
            count += len(zt)
        train_loss = total / max(1, count)
        val = evaluate(
            model, val_loader, dev,
            progress_weight=args.progress_weight,
        )
        sched.step()
        epoch_time = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_mse"].append(val["mse"])
        history["val_progress"].append(val["progress"])
        history["val_cosine"].append(val["cosine"])
        history["val_progress_rate"].append(val["progress_rate"])
        history["val_step_norm"].append(val["step_norm"])
        history["val_mse_per_subgoal"].append(val["mse_per_subgoal"])
        history["epoch_time_s"].append(epoch_time)
        (out / "history.json").write_text(json.dumps(history, indent=2))

        is_best = val["loss"] < best - 1e-6
        if is_best:
            best = val["loss"]
            best_epoch = epoch
            stale = 0
            torch.save({
                "state_dict": model.state_dict(),
                "args": vars(args),
                "latent_dim": emb.shape[1],
                "hidden": args.hidden,
                "n_sub": 3,
                "mean": mu,
                "std": sigma,
                "value": val,
                "epoch": epoch,
            }, out / "best.pt")
        else:
            stale += 1
        torch.save({
            "state_dict": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "value": val,
        }, out / "last.pt")

        eta = (time.time() - started) / (epoch + 1) * (
            args.epochs - epoch - 1
        ) / 3600
        print(
            f"epoch {epoch+1:03d}/{args.epochs} train={train_loss:.6f} "
            f"val={val['loss']:.6f} mse={val['mse']:.6f} "
            f"cos={val['cosine']:.4f} prog_rate={val['progress_rate']} "
            f"step={val['step_norm']:.3f} time={epoch_time:.1f}s "
            f"eta={eta:.1f}h", flush=True,
        )
        if stale >= args.patience:
            print(f"early stop at epoch {epoch+1}", flush=True)
            break

    summary = {
        "params": int(params),
        "best_epoch": best_epoch,
        "best_val_loss": best,
        "history": history,
        "train_samples": int(len(zt_tr)),
        "val_samples": int(len(zt_va)),
        "train_episodes": int(len(train_eps)),
        "val_episodes": int(len(val_eps)),
        "latent_dim": int(emb.shape[1]),
        "args": vars(args),
        "total_time_s": time.time() - started,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "best_epoch": best_epoch + 1,
        "best_val_loss": best,
        "val": history["val_loss"][best_epoch],
        "val_mse": history["val_mse"][best_epoch],
        "val_cosine": history["val_cosine"][best_epoch],
        "val_progress_rate": history["val_progress_rate"][best_epoch],
    }, indent=2), flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
