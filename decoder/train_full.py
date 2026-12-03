#!/usr/bin/env python
"""Full Cube decoder training (episode-level 95/5, precomputed embeddings).

Variants:
  cls  : CLSDecoder,  default 50 epochs, lr 1e-4
  conv : ConvDecoder, default 10 epochs, lr 1e-3

Data pipeline: sequential episode chunks from HDF5, shuffled at episode level
and frame-shuffled within each chunk. This avoids random per-frame HDF5 reads.

Checkpoints: epoch_XXX.pt (weights) every epoch, latest.pt (resume), best.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from torchvision.utils import make_grid, save_image

from models import CLSDecoder, ConvDecoder

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
EMB = "/zr/YCB/GCIDM/embeddings/cube.npz"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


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


def episode_split(n_episodes, val_fraction, seed):
    rng = np.random.default_rng(seed)
    eps = np.arange(n_episodes)
    rng.shuffle(eps)
    n_val = max(1, int(round(n_episodes * val_fraction)))
    val = np.sort(eps[:n_val])
    train = np.sort(eps[n_val:])
    return train, val


def iter_chunks(episodes, ep_off, ep_len, chunk_episodes):
    for i in range(0, len(episodes), chunk_episodes):
        eps = episodes[i:i + chunk_episodes]
        idx = np.concatenate([
            np.arange(ep_off[e], ep_off[e] + ep_len[e]) for e in eps
        ])
        yield idx


class ChunkPrefetcher:
    """Background reader: sequential episode chunks -> queue."""

    def __init__(self, episodes, ep_off, ep_len, chunk_episodes, qsize=2):
        self.q = queue.Queue(maxsize=qsize)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.episodes = episodes
        self.ep_off = ep_off
        self.ep_len = ep_len
        self.chunk_episodes = chunk_episodes
        self.thread.start()

    def _worker(self):
        try:
            emb_data = np.load(EMB, mmap_mode="r")["embeddings"]
            with h5py.File(H5, "r") as f:
                for i in range(0, len(self.episodes), self.chunk_episodes):
                    eps = self.episodes[i:i + self.chunk_episodes]
                    # Read each episode as a contiguous slice. Integer-array
                    # indexing (f["pixels"][idx]) is element-wise and ~50x
                    # slower even when idx is contiguous.
                    pix = np.concatenate([
                        f["pixels"][self.ep_off[e]:self.ep_off[e] + self.ep_len[e]]
                        for e in eps
                    ], axis=0)
                    idx = np.concatenate([
                        np.arange(self.ep_off[e], self.ep_off[e] + self.ep_len[e])
                        for e in eps
                    ])
                    emb = np.asarray(emb_data[idx], dtype=np.float32)
                    self.q.put((emb, pix))
            self.q.put(None)
        except Exception as exc:  # noqa: BLE001
            self.q.put(exc)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item


def to_batch(pix, emb, sel, device):
    xb = torch.from_numpy(pix[sel]).permute(0, 3, 1, 2).float()
    xb = xb.div_(127.5).sub_(1.0).to(device, non_blocking=True)
    yb = torch.from_numpy(emb[sel]).to(device, non_blocking=True)
    return xb, yb


def train_epoch(model, opt, train_eps, ep_off, ep_len, args, device, rng):
    prefetch = ChunkPrefetcher(
        train_eps, ep_off, ep_len, args.chunk_episodes, qsize=2
    )
    model.train()
    total, count = 0.0, 0
    use_bf16 = args.bf16 and device.type == "cuda"
    for emb_chunk, pix_chunk in prefetch:
        n = len(emb_chunk)
        perm = rng.permutation(n)
        for s in range(0, n, args.batch_size):
            sel = perm[s:s + args.batch_size]
            if len(sel) < 2:
                continue
            xb, yb = to_batch(pix_chunk, emb_chunk, sel, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                pred = model(yb)
                loss = F.mse_loss(pred, xb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(sel)
            count += len(sel)
    return total / max(1, count), count


@torch.no_grad()
def eval_epoch(model, val_eps, ep_off, ep_len, args, device):
    prefetch = ChunkPrefetcher(
        val_eps, ep_off, ep_len, args.val_chunk_episodes, qsize=2
    )
    model.eval()
    total, count = 0.0, 0
    use_bf16 = args.bf16 and device.type == "cuda"
    for emb_chunk, pix_chunk in prefetch:
        n = len(emb_chunk)
        for s in range(0, n, args.batch_size):
            sel = np.arange(s, min(s + args.batch_size, n))
            xb, yb = to_batch(pix_chunk, emb_chunk, sel, device)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                pred = model(yb)
                loss = F.mse_loss(pred, xb)
            total += float(loss) * len(sel)
            count += len(sel)
    return total / max(1, count), count


@torch.no_grad()
def quality_report(model, val_eps, ep_off, ep_len, args, device, out):
    ep = int(val_eps[0])
    start = int(ep_off[ep])
    end = start + int(ep_len[ep])
    with h5py.File(H5, "r") as f:
        pix = f["pixels"][start:end]
    emb = np.load(EMB, mmap_mode="r")["embeddings"][start:end]
    x = torch.from_numpy(pix).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    y = torch.from_numpy(emb).float()
    mse, ssims = 0.0, []
    model.eval()
    use_bf16 = args.bf16 and device.type == "cuda"
    for s in range(0, len(x), args.batch_size):
        xb = x[s:s + args.batch_size].to(device)
        yb = y[s:s + args.batch_size].to(device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            pred = model(yb)
        mse += float(F.mse_loss(pred, xb, reduction="sum"))
        ssims.append(float(ssim(
            (pred.float() + 1) / 2, (xb + 1) / 2, data_range=1.0
        )))
    n = len(x)
    mse = mse / (n * 3 * 224 * 224)
    psnr = 10 * math.log10(4.0 / mse) if mse > 0 else None
    rec4 = model(y[:4].to(device)).float().cpu()
    grid = make_grid(
        torch.cat([(x[:4] + 1) / 2, (rec4 + 1) / 2]),
        nrow=4, padding=2,
    )
    save_image(grid, out / "recon.png")
    report = {
        "val_episode": ep,
        "frames": n,
        "mse": mse,
        "psnr_db": psnr,
        "ssim": float(np.mean(ssims)),
    }
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["cls", "conv"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--chunk-episodes", type=int, default=32)
    p.add_argument("--val-chunk-episodes", type=int, default=32)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    epochs = args.epochs if args.epochs is not None else (
        50 if args.variant == "cls" else 10
    )
    lr = args.lr if args.lr is not None else (
        1e-4 if args.variant == "cls" else 1e-3
    )
    warmup = args.warmup if args.warmup is not None else (
        5 if args.variant == "cls" else 1
    )
    out = Path(args.output_dir or f"/zr/YCB/LEAP/decoder/full/{args.variant}")
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(H5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        n_ep = len(ep_len)
    train_eps, val_eps = episode_split(n_ep, args.val_fraction, args.seed)
    train_frames = int(ep_len[train_eps].sum())
    val_frames = int(ep_len[val_eps].sum())

    (out / "split.json").write_text(json.dumps({
        "n_episodes": int(n_ep),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "train_episodes": train_eps.tolist(),
        "val_episodes": val_eps.tolist(),
        "train_frames": train_frames,
        "val_frames": val_frames,
    }, indent=2))
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    model = build_model(args.variant).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(
            math.pi * (ep - warmup) / max(1, epochs - warmup)
        ))

    sched = LambdaLR(opt, lr_lambda)
    start_epoch = 0
    best_val = float("inf")
    best_epoch = -1
    history = {"train_loss": [], "val_loss": [], "epoch_time_s": []}

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        best_epoch = int(ckpt.get("best_epoch", best_epoch))
        if (out / "history.json").exists():
            history = json.loads((out / "history.json").read_text())
            for k in history:
                history[k] = history[k][:start_epoch]
        print(f"[resume] from epoch {start_epoch}", flush=True)

    print(f"[{args.variant}] params={params:,} epochs={epochs} "
          f"lr={lr} batch={args.batch_size} warmup={warmup} "
          f"train_frames={train_frames} val_frames={val_frames} "
          f"bf16={args.bf16}", flush=True)

    if args.dry_run:
        rng = np.random.default_rng(args.seed)
        prefetch = ChunkPrefetcher(
            train_eps[:args.chunk_episodes], ep_off, ep_len,
            args.chunk_episodes, qsize=1,
        )
        emb_chunk, pix_chunk = next(iter(prefetch))
        sel = np.arange(min(args.batch_size, len(emb_chunk)))
        xb, yb = to_batch(pix_chunk, emb_chunk, sel, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=args.bf16 and device.type == "cuda",
        ):
            pred = model(yb)
            loss = F.mse_loss(pred, xb)
        loss.backward()
        opt.step()
        sync(device)
        print(f"[dry-run] batch={len(sel)} loss={float(loss):.6f} "
              f"peak_mem={torch.cuda.max_memory_allocated(device)/1e6:.0f}MB",
              flush=True)
        return

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()

    for epoch in range(start_epoch, epochs):
        rng = np.random.default_rng(args.seed + epoch)
        eps_order = train_eps.copy()
        rng.shuffle(eps_order)
        sync(device)
        t0 = time.time()
        train_loss, train_n = train_epoch(
            model, opt, eps_order, ep_off, ep_len, args, device, rng
        )
        t_train = time.time() - t0
        t0 = time.time()
        val_loss, val_n = eval_epoch(
            model, val_eps, ep_off, ep_len, args, device
        )
        t_val = time.time() - t0
        epoch_time = t_train + t_val
        sched.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_time_s"].append(epoch_time)
        (out / "history.json").write_text(json.dumps(history, indent=2))

        is_best = val_loss < best_val
        if is_best:
            best_val, best_epoch = val_loss, epoch
        state = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "best_val": best_val,
            "best_epoch": best_epoch,
            "args": vars(args),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(state, out / "latest.pt")
        torch.save(
            {"epoch": epoch, "state_dict": model.state_dict(),
             "train_loss": train_loss, "val_loss": val_loss},
            out / f"epoch_{epoch+1:03d}.pt",
        )
        if is_best:
            torch.save(state, out / "best.pt")

        elapsed = time.time() - started
        done = epoch + 1 - start_epoch
        eta = elapsed / max(1, done) * (epochs - epoch - 1) / 3600
        print(
            f"[{args.variant}] epoch {epoch+1:03d}/{epochs} "
            f"train={train_loss:.6f} val={val_loss:.6f} "
            f"time={epoch_time/60:.1f}min eta={eta:.1f}h "
            f"best={best_val:.6f}@{best_epoch+1}",
            flush=True,
        )

    # Load best weights for the final quality report.
    best_path = out / "best.pt"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
    quality = quality_report(
        model, val_eps, ep_off, ep_len, args, device, out
    )
    summary = {
        "variant": args.variant,
        "params": int(params),
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": lr,
        "warmup": warmup,
        "bf16": args.bf16,
        "train_frames": train_frames,
        "val_frames": val_frames,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "best_val_psnr_db": (
            10 * math.log10(4.0 / best_val) if best_val > 0 else None
        ),
        "final_val_mse": history["val_loss"][-1],
        "quality": quality,
        "peak_gpu_mem_mb": (
            torch.cuda.max_memory_allocated(device) / 1e6
            if device.type == "cuda" else 0.0
        ),
        "total_time_s": time.time() - started,
        "history": history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "variant": args.variant,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "quality": quality,
    }, indent=2), flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
