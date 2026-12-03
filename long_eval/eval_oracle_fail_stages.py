#!/usr/bin/env python
"""Evaluate LEAP on oracle failure stages.

For every 25-frame oracle stage (z_t -> z_t+25) in the oracle-failure tasks,
set the environment to the stage's true start and target, plan one 25-step
no-physical LEAP action chunk from the true z_t to true z_g, and execute it.
This isolates the low-level LEAP planner from the four-stage open-loop chain.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", "/root/.stable-wm")

ROOT = Path("/zr/YCB/LEAP")
EXPDIR = ROOT / "long_eval"
for p in (ROOT, EXPDIR, ROOT / "low_level"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import stable_worldmodel as swm
from stable_worldmodel import PlanConfig

from hierarchical import LatentStartSolver
from leap.config import get_spec
from leap.train import load_proposal, proposal_metadata
from leap.utils import build_img_transform, build_process, load_lewm

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
ORACLE = ROOT / "long_eval/results/cube_hier_oracle_n100_thr8"


class PlaybackPolicy:
    """Return a precomputed 25-step raw action chunk."""

    def __init__(self, plans):
        self.plans = np.asarray(plans, dtype=np.float32)
        self.step = 0

    def set_env(self, env):
        self.env = env
        self.n = int(env.num_envs)

    def get_action(self, info, **kwargs):
        actions = self.plans[:, self.step].copy()
        self.step += 1
        return actions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle-dir", default=str(ORACLE))
    p.add_argument("--output-dir", default=str(EXPDIR / "results/oracle_fail_stages"))
    p.add_argument("--min-block-distance", type=float, default=0.08)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--solver-batch-size", type=int, default=8)
    args = p.parse_args()

    oracle_dir = Path(args.oracle_dir)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    spec = get_spec("cube")
    metrics = json.loads((oracle_dir / "metrics.json").read_text())
    predictions = np.load(oracle_dir / "predictions.npz")
    rows = predictions["rows"]
    recs = metrics["episode_records"]
    failures = [r for r in recs if not r["success"]]
    emb = np.load(spec.embeddings_path)["embeddings"].astype(np.float32)

    with h5py.File(H5, "r") as f:
        block = f["privileged_block_0_pos"][:].astype(np.float64)

    stage_records = []
    for rec in failures:
        idx = int(rec["index"])
        base_row = int(rows[idx])
        for k in range(4):
            start_row = base_row + 25 * k
            goal_row = start_row + 25
            stage_start = int(rec["start"]) + 25 * k
            block_dist = float(
                np.linalg.norm(block[start_row] - block[goal_row])
            )
            stage_records.append({
                "task_index": idx,
                "episode": int(rec["episode"]),
                "task_start": int(rec["start"]),
                "stage": k + 1,
                "stage_start": stage_start,
                "start_row": start_row,
                "goal_row": goal_row,
                "block_goal_distance": block_dist,
                "z_t": emb[start_row],
                "z_g": emb[goal_row],
            })

    selected = [
        r for r in stage_records
        if r["block_goal_distance"] > args.min_block_distance
    ]
    n = len(selected)
    if n == 0:
        raise RuntimeError("no stage intervals selected")
    print(f"oracle failures: {len(failures)} tasks")
    print(f"stage intervals: {len(stage_records)} total, {n} selected "
          f"(block distance > {args.min_block_distance})")

    model = load_lewm(spec.checkpoint, device=str(device))
    model.eval(); model.requires_grad_(False)
    proposal = load_proposal(
        ROOT / "low_level/checkpoints/cube/proposal.pt",
        device=device,
    )
    meta = proposal_metadata(
        ROOT / "low_level/checkpoints/cube/proposal.pt"
    )
    dataset = swm.data.HDF5Dataset(spec.dataset_name, keys_to_cache=spec.cache_keys)
    scaler = build_process(dataset, ["action"])["action"]

    world = swm.World(
        env_name=spec.env_name,
        num_envs=n,
        max_episode_steps=55,
        image_shape=(224, 224),
        **dict(spec.world_kwargs),
    )
    solver = LatentStartSolver(
        model=model,
        proposal=proposal,
        action_mean=np.asarray(meta["action_mean"], dtype=np.float32),
        action_std=np.asarray(meta["action_std"], dtype=np.float32),
        candidates=spec.candidates,
        device=device,
        batch_size=args.solver_batch_size,
        seed=42,
    )
    solver.configure(
        action_space=world.envs.action_space,
        n_envs=n,
        config=PlanConfig(horizon=5, receding_horizon=5, action_block=5),
    )

    zt = np.stack([r["z_t"] for r in selected])
    zg = np.stack([r["z_g"] for r in selected])
    t0 = time.perf_counter()
    out = solver.solve_latents(zt, zg)
    plan_s = time.perf_counter() - t0
    actions = out["actions"].numpy()  # (n,5,25)
    actions = scaler.inverse_transform(
        actions.reshape(-1, spec.action_dim)
    ).reshape(n, 25, spec.action_dim).astype(np.float32)

    policy = PlaybackPolicy(actions)
    world.set_policy(policy)
    t0 = time.perf_counter()
    result = world.evaluate(
        dataset=dataset,
        episodes_idx=[r["episode"] for r in selected],
        start_steps=[r["stage_start"] for r in selected],
        goal_offset=25,
        eval_budget=25,
        callables=spec.callables,
    )
    world.close()
    wall_s = time.perf_counter() - t0

    success = np.asarray(result["episode_successes"], dtype=bool)
    by_stage = {}
    for stage in (1, 2, 3, 4):
        ids = [i for i, r in enumerate(selected) if r["stage"] == stage]
        if ids:
            by_stage[f"stage{stage}"] = {
                "n": len(ids),
                "successes": int(success[ids].sum()),
                "success_rate": float(success[ids].mean() * 100.0),
            }
    summary = {
        "source_oracle_failures": len(failures),
        "stage_intervals_total": len(stage_records),
        "selected_stage_intervals": n,
        "min_block_distance": args.min_block_distance,
        "success_rate": float(success.mean() * 100.0),
        "successes": int(success.sum()),
        "num_eval": n,
        "by_stage": by_stage,
        "plan_time_s": float(plan_s),
        "plan_time_per_stage_s": float(plan_s / n),
        "wall_s": float(wall_s),
    }
    payload = {
        "protocol": {
            "description": "oracle 25-frame stage start/goal -> one no-physical LEAP 25-step plan",
            "goal_offset": 25,
            "eval_budget": 25,
            "min_block_distance": args.min_block_distance,
            "planner": "no_physical_state LEAP",
            "number_of_oracle_failure_tasks": len(failures),
            "stage_selection": "all four 25-frame stages of every oracle failure",
        },
        "summary": summary,
        "stages": [
            {
                "task_index": int(r["task_index"]),
                "episode": int(r["episode"]),
                "task_start": int(r["task_start"]),
                "stage": int(r["stage"]),
                "stage_start": int(r["stage_start"]),
                "block_goal_distance": float(r["block_goal_distance"]),
                "success": bool(success[i]),
            }
            for i, r in enumerate(selected)
        ],
    }
    (outdir / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved {outdir}")


if __name__ == "__main__":
    main()
