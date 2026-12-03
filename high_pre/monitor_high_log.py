#!/usr/bin/env python
"""Reconstruct/append a text training log from history.json while training runs."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()

    run = Path(args.run_dir)
    history_path = run / "history.json"
    log_path = run / "train.log"
    written = 0
    header_done = False

    while True:
        alive = True
        try:
            os.kill(args.pid, 0)
        except OSError:
            alive = False

        if history_path.exists():
            try:
                h = json.loads(history_path.read_text())
            except json.JSONDecodeError:
                h = None
            if h is not None:
                n = len(h.get("train_loss", []))
                if n > written:
                    with open(log_path, "a") as f:
                        if not header_done:
                            f.write(
                                "# reconstructed from history.json "
                                "(tee failed because runs/ did not exist)\n"
                                f"# run={run} pid={args.pid} epochs={args.epochs}\n"
                            )
                            header_done = True
                        for i in range(written, n):
                            pr = h["val_progress_rate"][i]
                            f.write(
                                f"epoch {i+1:03d}/{args.epochs} "
                                f"train={h['train_loss'][i]:.6f} "
                                f"val={h['val_loss'][i]:.6f} "
                                f"mse={h['val_mse'][i]:.6f} "
                                f"cos={h['val_cosine'][i]:.4f} "
                                f"prog_rate={pr} "
                                f"step={h['val_step_norm'][i]:.3f} "
                                f"time={h['epoch_time_s'][i]:.1f}s\n"
                            )
                    written = n

        if not alive:
            with open(log_path, "a") as f:
                f.write(f"# process {args.pid} exited\n")
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
