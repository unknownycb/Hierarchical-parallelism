#!/usr/bin/env python
"""Train the no-physical-state LEAP proposal.

Input:  z_t, z_g only (192 + 192 = 384)
Output: 5 action blocks
No context, no decoder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = "/zr/YCB/LEAP"
EXPDIR = Path(__file__).resolve().parent
sys.path.insert(0, ROOT)
sys.path.insert(0, str(EXPDIR))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from leap.config import get_spec  # noqa: E402
from leap.train import save_proposal, train_proposal  # noqa: E402
from common import build_no_context_dataset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["tworoom", "cube"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=100000)
    p.add_argument("--proposal-epochs", type=int, default=50)
    p.add_argument("--proposal-batch-size", type=int, default=512)
    p.add_argument("--proposal-hidden", type=int, default=512)
    p.add_argument("--proposal-lr", type=float, default=1e-3)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    spec = get_spec(args.dataset)
    device = torch.device(args.device)
    output = Path(args.output_dir or (
        f"low_level/checkpoints/{spec.name}"
    ))
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"building no-context proposal data for {spec.name}...")
    data = build_no_context_dataset(
        spec, max_samples=args.max_samples, seed=args.seed
    )
    train, val = data["train"], data["val"]
    latent_dim = int(train["z_t"].shape[1])
    context_dim = 0
    input_dim = 2 * latent_dim
    print(
        f"train={len(train['z_t'])} val={len(val['z_t'])} "
        f"latent_dim={latent_dim} input_dim={input_dim} "
        f"target_shape={train['actions'].shape[1:]}"
    )

    model, history = train_proposal(
        train, val,
        action_dim=spec.action_dim,
        action_block=spec.action_block,
        horizon=spec.horizon,
        context_dim=context_dim,
        hidden=args.proposal_hidden,
        epochs=args.proposal_epochs,
        batch_size=args.proposal_batch_size,
        lr=args.proposal_lr,
        device=device,
        seed=args.seed,
    )

    save_proposal(
        output / "proposal.pt", model,
        latent_dim=latent_dim,
        hidden=args.proposal_hidden,
        action_dim=spec.action_dim,
        action_block=spec.action_block,
        horizon=spec.horizon,
        context_dim=context_dim,
        action_mean=data["action_mean"],
        action_std=data["action_std"],
        dataset=spec.name,
        seed=args.seed,
        ablation="no_physical_state",
    )
    (output / "proposal_history.json").write_text(json.dumps(history, indent=2))
    params = sum(p.numel() for p in model.parameters())
    summary = {
        "dataset": spec.name,
        "ablation": "no_physical_state",
        "seed": args.seed,
        "device": str(device),
        "proposal_config": {
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "context_dim": context_dim,
            "hidden": args.proposal_hidden,
            "epochs": args.proposal_epochs,
            "batch_size": args.proposal_batch_size,
            "lr": args.proposal_lr,
            "max_samples": args.max_samples,
        },
        "data": {
            "train_rows": int(len(train["z_t"])),
            "val_rows": int(len(val["z_t"])),
            "target_shape": list(train["actions"].shape[1:]),
        },
        "params": int(params),
        "history": history,
    }
    (output / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {output / 'proposal.pt'} ({params} params)")
    print(json.dumps({"best_epoch": history["best_epoch"],
                      "best_val_loss": history["best_val_loss"]}, indent=2))


if __name__ == "__main__":
    main()
