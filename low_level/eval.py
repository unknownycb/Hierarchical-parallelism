#!/usr/bin/env python
"""Evaluate the no-physical-state LEAP ablation.

Default protocol follows the main LEAP evaluation:
  goal_offset=25, eval_budget=50, n=50, seed=42, same starts.

Planner inputs are restricted to pixels / goal / terminated only.
No decoder, no terminal energy, no physical descriptors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = "/zr/YCB/LEAP"
EXPDIR = Path(__file__).resolve().parent
sys.path.insert(0, ROOT)
sys.path.insert(0, str(EXPDIR))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel import PlanConfig  # noqa: E402
from stable_worldmodel.policy import WorldModelPolicy  # noqa: E402

from leap.config import get_spec  # noqa: E402
from leap.data import build_valid_mask, split_episodes  # noqa: E402
from leap.train import load_proposal, proposal_metadata  # noqa: E402
from leap.utils import (  # noqa: E402
    build_img_transform,
    build_process,
    load_lewm,
    sample_eval_rows,
)
from common import (  # noqa: E402
    LatentOnlySolver,
    PlanTracker,
    ProposalOnlySolver,
    StepRecorder,
    instrument_env,
    instrument_policy,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["tworoom", "cube"])
    p.add_argument("--num-eval", type=int, default=50)
    p.add_argument("--goal-offset", type=int, default=25)
    p.add_argument("--eval-budget", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--solver-batch-size", type=int, default=8)
    p.add_argument("--candidates", type=int, default=None,
                   help="override the number of proposal candidates (K)")
    p.add_argument("--proposal-only", action="store_true",
                   help="skip L-BFGS and execute the projected proposal center")
    p.add_argument("--held-out", action="store_true",
                   help="sample starts only from the 5%% episodes excluded from proposal training")
    p.add_argument("--starts-file", default=None,
                   help="JSON with fixed global row indices (see make_starts.py)")
    p.add_argument("--proposal", default=None)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    spec = get_spec(args.dataset)
    device = torch.device(args.device)
    proposal_path = args.proposal or (
        f"low_level/checkpoints/{spec.name}/proposal.pt"
    )
    suffix = ("_proposal_only" if args.proposal_only else "") + (
        "_heldout" if args.held_out else ""
    )
    outdir = Path(args.output_dir or (
        f"low_level/results/{spec.name}_n{args.num_eval}{suffix}"
    ))
    outdir.mkdir(parents=True, exist_ok=True)

    # --- same evaluation rows as the main LEAP run ---
    dataset = swm.data.HDF5Dataset(spec.dataset_name, keys_to_cache=spec.cache_keys)
    ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_idx = dataset.get_col_data(ep_col)
    step_idx = dataset.get_col_data("step_idx")
    ep_len = dataset.get_col_data("ep_len")
    if args.starts_file:
        starts_data = json.loads(Path(args.starts_file).read_text())
        rows = np.asarray(starts_data["rows"], dtype=np.int64)
        if len(rows) != args.num_eval:
            raise ValueError(
                f"starts file has {len(rows)} rows, expected {args.num_eval}"
            )
        print(f"fixed starts: {args.starts_file} "
              f"({len(np.unique(ep_idx[rows]))} episodes)")
    elif args.held_out:
        actions = dataset.get_col_data("action")
        valid = build_valid_mask(
            ep_idx, step_idx, ep_len, actions,
            goal_offset=args.goal_offset, plan_len=25,
        )
        _, val_rows = split_episodes(
            ep_idx, valid, val_fraction=0.05, seed=args.seed
        )
        if len(val_rows) < args.num_eval:
            raise ValueError(
                f"only {len(val_rows)} held-out rows, requested {args.num_eval}"
            )
        rng = np.random.default_rng(args.seed)
        rows = np.sort(rng.choice(val_rows, size=args.num_eval, replace=False))
        print(f"held-out eval: {len(np.unique(ep_idx[rows]))} episodes, "
              f"{len(val_rows)} candidate rows")
    else:
        rows = sample_eval_rows(
            ep_idx, step_idx, ep_len, args.num_eval,
            goal_offset=args.goal_offset, seed=args.seed,
        )
    episodes = ep_idx[rows].tolist()
    starts = step_idx[rows].tolist()
    print(f"dataset={spec.name} n={len(episodes)} offset={args.goal_offset} "
          f"budget={args.eval_budget}")
    print(f"starts episodes[:5]={episodes[:5]} starts[:5]={starts[:5]}")

    # --- model + proposal ---
    model = load_lewm(spec.checkpoint, device=str(device))
    model.eval()
    model.requires_grad_(False)
    proposal = load_proposal(proposal_path, device=device)
    meta = proposal_metadata(proposal_path)
    if int(meta.get("context_dim", -1)) != 0:
        raise ValueError(f"expected context_dim=0, got {meta.get('context_dim')}")
    if int(meta["input_dim"]) != 2 * int(meta["latent_dim"]):
        raise ValueError(
            f"expected input_dim=2*latent_dim, got {meta['input_dim']}"
        )

    solver_cls = ProposalOnlySolver if args.proposal_only else LatentOnlySolver
    candidates = args.candidates if args.candidates is not None else spec.candidates
    solver = solver_cls(
        model=model,
        proposal=proposal,
        action_mean=np.asarray(meta["action_mean"], dtype=np.float32),
        action_std=np.asarray(meta["action_std"], dtype=np.float32),
        candidates=candidates,
        device=device,
        batch_size=args.solver_batch_size,
        seed=args.seed,
    )
    process = build_process(dataset, ["action"])
    tf = build_img_transform(224)
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(
            horizon=5, receding_horizon=5, action_block=5, warm_start=False
        ),
        process=process,
        transform={"pixels": tf, "goal": tf},
    )

    world = swm.World(
        env_name=spec.env_name,
        num_envs=len(episodes),
        max_episode_steps=2 * max(args.eval_budget, args.goal_offset) + 5,
        image_shape=(224, 224),
        **dict(spec.world_kwargs),
    )
    world.set_policy(policy)

    recorder = StepRecorder(len(episodes), args.eval_budget)
    tracker = PlanTracker(len(episodes))
    env_times: list[float] = []
    instrument_policy(policy, solver, tracker, recorder, device)
    instrument_env(world, recorder, env_times, device)

    t0 = time.perf_counter()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=starts,
        goal_offset=args.goal_offset,
        eval_budget=args.eval_budget,
        episodes_idx=episodes,
        callables=spec.callables,
    )
    wall_s = time.perf_counter() - t0

    ep_lengths = recorder.episode_lengths()
    tracker.finalize(ep_lengths)
    plan_ms = 1000 * np.asarray(
        [e["time_s"] for e in tracker.events], dtype=float
    )
    solver_ms = 1000 * np.asarray(
        [e["solver_time_s"] for e in tracker.events if e["solver_time_s"] is not None],
        dtype=float,
    )
    n = len(episodes)
    total_plan_s = float(plan_ms.sum() / 1000)
    total_solver_s = float(solver_ms.sum() / 1000)
    total_env_s = float(sum(env_times))

    summary = {
        "dataset": spec.name,
        "ablation": "no_physical_state",
        "planner": "proposal_only" if args.proposal_only else "latent_only",
        "success_rate": float(metrics["success_rate"]),
        "successes": int(np.sum(recorder.successes)),
        "num_eval": n,
        "goal_offset": args.goal_offset,
        "eval_budget": args.eval_budget,
        "seed": args.seed,
        "held_out": args.held_out,
        "proposal": proposal_path,
        "proposal_metadata": {
            "input_dim": int(meta["input_dim"]),
            "latent_dim": int(meta["latent_dim"]),
            "context_dim": int(meta["context_dim"]),
            "hidden": int(meta["hidden"]),
        },
        "plans_total": int(len(tracker.events)),
        "plans_per_task": float(np.mean(tracker.plans)),
        "steps_per_task": float(np.mean(ep_lengths)),
        "steps_per_plan": (
            float(np.mean(tracker.steps_between)) if tracker.steps_between else None
        ),
        "plan_time_ms_mean": (
            float(np.mean(plan_ms)) if len(plan_ms) else None
        ),
        "plan_time_ms_median": (
            float(np.median(plan_ms)) if len(plan_ms) else None
        ),
        "solver_time_ms_mean": (
            float(np.mean(solver_ms)) if len(solver_ms) else None
        ),
        "total_plan_time_s": total_plan_s,
        "total_solver_time_s": total_solver_s if len(solver_ms) else None,
        "total_env_time_s": total_env_s,
        "wall_s": float(wall_s),
        "plan_time_per_task_s": total_plan_s / n,
        "env_time_per_task_s": total_env_s / n,
        "wall_per_task_s": wall_s / n,
        "plan_share_of_compute": (
            total_plan_s / (total_plan_s + total_env_s)
            if (total_plan_s + total_env_s) > 0 else None
        ),
        "episode_steps": ep_lengths.tolist(),
        "plans_per_env": tracker.plans.tolist(),
        "plan_times_ms": plan_ms.tolist(),
        "solver_times_ms": solver_ms.tolist(),
        "plan_events": tracker.events,
        "episodes": episodes,
        "starts": starts,
        "config": {
            "candidates": candidates,
            "proposal_only": args.proposal_only,
            "horizon": 5,
            "receding_horizon": 5,
            "action_block": 5,
            "solver_batch_size": args.solver_batch_size,
            "device": str(device),
        },
    }
    (outdir / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps({
        "method": "proposal_only" if args.proposal_only else "no_physical_state",
        "success_rate": summary["success_rate"],
        "successes": summary["successes"],
        "num_eval": summary["num_eval"],
        "plans_per_task": round(summary["plans_per_task"], 3),
        "steps_per_task": round(summary["steps_per_task"], 3),
        "steps_per_plan": round(summary["steps_per_plan"], 3),
        "plan_time_ms_mean": round(summary["plan_time_ms_mean"], 1),
        "plan_time_per_task_s": round(summary["plan_time_per_task_s"], 4),
        "wall_per_task_s": round(summary["wall_per_task_s"], 3),
    }, indent=2))
    print(f"saved {outdir / 'metrics.json'}")


if __name__ == "__main__":
    main()
