#!/usr/bin/env python
"""Hierarchical long-horizon evaluation on Cube, offset=100.

High level: MSE-only predictor from high_pre/runs/high_mlp_mse.
Low level: no-physical-state LEAP proposal, four 25-step plans per task.
Protocol:
  * starts only from the 5% held-out episodes (seed 42)
  * goal_offset = 100
  * four segments: z_t->g1, g1->g2, g2->g3, g3->z_g
  * threshold 8.0 raw L2 for g1/g2/g3
  * if a segment misses its subgoal in 25 steps, continue to the next segment
  * final success = environment terminated (default criterion)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", "/root/.stable-wm")

ROOT = Path("/zr/YCB/LEAP")
EXPDIR = Path(__file__).resolve().parent
for p in (ROOT, EXPDIR, ROOT / "high_pre", ROOT / "low_level"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel import PlanConfig  # noqa: E402

from leap.config import get_spec  # noqa: E402
from leap.data import (  # noqa: E402
    build_valid_mask,
    episode_metadata,
    split_episodes,
)
from leap.train import load_proposal, proposal_metadata  # noqa: E402
from leap.utils import (  # noqa: E402
    build_img_transform,
    build_process,
    load_lewm,
)
from hierarchical import (  # noqa: E402
    HierarchicalPolicy,
    LatentStartSolver,
    perturb_subgoals,
    rollout_latents,
    run_hierarchical,
)
from train_high import HighPredictor  # noqa: E402


def load_high(run_dir: Path, device: torch.device):
    ckpt = torch.load(
        run_dir / "best.pt", map_location=device, weights_only=False
    )
    model = HighPredictor(
        latent_dim=int(ckpt["latent_dim"]),
        hidden=int(ckpt["hidden"]),
        n_sub=int(ckpt["n_sub"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.requires_grad_(False)
    stats = np.load(run_dir / "latent_stats.npz")
    return model, stats["mean"], stats["std"], ckpt


def check_heldout(
    spec, high_val_eps: set[int], starts_eps: np.ndarray
) -> dict:
    ep_idx, step_idx, ep_len, actions = episode_metadata(spec.h5_path)
    valid = build_valid_mask(
        ep_idx, step_idx, ep_len, actions,
        goal_offset=spec.goal_offset, plan_len=spec.plan_len,
    )
    _, low_val_rows = split_episodes(
        ep_idx, valid, val_fraction=0.05, seed=42
    )
    low_val_eps = set(np.unique(ep_idx[low_val_rows]).tolist())
    starts_set = set(np.unique(starts_eps).tolist())
    return {
        "high_val_episodes": len(high_val_eps),
        "low_val_episodes": len(low_val_eps),
        "intersection": len(high_val_eps & low_val_eps),
        "starts_episodes": len(starts_set),
        "starts_all_in_high_val": bool(starts_set <= high_val_eps),
        "starts_all_in_low_val": bool(starts_set <= low_val_eps),
        "high_val_equals_low_val": bool(high_val_eps == low_val_eps),
    }


def summarize(result: dict, n: int, plan_s: float, wall_s: float) -> dict:
    recs = result["episodes"]
    success = np.asarray([r["success"] for r in recs], dtype=bool)
    steps = np.asarray([r["steps"] for r in recs], dtype=np.int64)
    stage_steps = np.asarray([r["stage_steps"] for r in recs], dtype=np.int64)
    reached = np.asarray(
        [r["subgoal_reached"] for r in recs], dtype=bool
    )
    missed = np.asarray([r["subgoal_miss"] for r in recs], dtype=bool)
    reach_dist = np.asarray(
        [[np.nan if x is None else x for x in r["reach_distance"]] for r in recs],
        dtype=np.float64,
    )
    end_dist = np.asarray(
        [[np.nan if x is None else x for x in r["stage_end_distance"]] for r in recs],
        dtype=np.float64,
    )
    trigger_count = np.asarray(
        [r.get("monitor_triggers", [0, 0, 0, 0]) for r in recs],
        dtype=np.int64,
    )
    repair_steps = np.asarray(
        [r.get("repair_steps", [0, 0, 0, 0]) for r in recs],
        dtype=np.int64,
    )
    repair_plan_s = float(sum(
        e.get("plan_time_s", 0.0)
        for r in recs for e in r.get("trigger_events", [])
    ))
    executed = stage_steps > 0
    reach_given = [
        float(reached[executed[:, k], k].mean()) if executed[:, k].any() else None
        for k in range(3)
    ]
    miss_given = [
        float(missed[executed[:, k], k].mean()) if executed[:, k].any() else None
        for k in range(3)
    ]
    terminated_before_end = [
        int(np.sum(executed[:, k] & ~reached[:, k] & ~missed[:, k]))
        for k in range(3)
    ]
    return {
        "success_rate": float(success.mean() * 100.0),
        "successes": int(success.sum()),
        "num_eval": int(n),
        "steps_per_task": float(steps.mean()),
        "steps_success_only": (
            float(steps[success].mean()) if success.any() else None
        ),
        "subgoal_reach_rate": reached.mean(axis=0).tolist(),
        "subgoal_miss_rate": missed.mean(axis=0).tolist(),
        "subgoal_reach_rate_given_stage_executed": reach_given,
        "subgoal_miss_rate_given_stage_executed": miss_given,
        "stage_terminated_before_end": terminated_before_end,
        "stage_executed_count": executed.sum(axis=0).astype(int).tolist(),
        "stage_steps_mean": stage_steps.mean(axis=0).tolist(),
        "stage_steps_when_executed": [
            float(stage_steps[executed[:, k], k].mean())
            if executed[:, k].any() else None
            for k in range(4)
        ],
        "stage_steps_success_only": (
            stage_steps[success].mean(axis=0).tolist()
            if success.any() else None
        ),
        "reach_distance_mean": [
            None if np.all(np.isnan(reach_dist[:, k]))
            else float(np.nanmean(reach_dist[:, k]))
            for k in range(3)
        ],
        "stage_end_distance_mean": [
            None if np.all(np.isnan(end_dist[:, k]))
            else float(np.nanmean(end_dist[:, k]))
            for k in range(4)
        ],
        "success_without_g1": int(np.sum(success & ~reached[:, 0])),
        "success_after_g1": int(np.sum(success & reached[:, 0])),
        "monitor_trigger_rate": float(
            np.mean(trigger_count.sum(axis=1) > 0)
        ),
        "monitor_triggers_per_task": float(trigger_count.sum() / n),
        "monitor_triggers_per_stage": trigger_count.mean(axis=0).tolist(),
        "repair_steps_per_task": float(repair_steps.sum() / n),
        "repair_plan_time_s": repair_plan_s,
        "repair_plan_time_per_task_s": float(repair_plan_s / n),
        "plan_time_s": float(plan_s),
        "plan_time_per_task_s": float(plan_s / n),
        "wall_s": float(wall_s),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="cube", choices=["cube"])
    p.add_argument("--num-eval", type=int, default=100)
    p.add_argument("--goal-offset", type=int, default=100)
    p.add_argument("--eval-budget", type=int, default=100)
    p.add_argument("--threshold", type=float, default=8.0)
    p.add_argument(
        "--noise-radius", type=float, default=0.0,
        help="raw latent L2 perturbation applied to g1/g2/g3 before planning",
    )
    p.add_argument("--noise-seed", type=int, default=2026)
    p.add_argument(
        "--monitor-mode", choices=["none", "latent_tube"], default="none",
    )
    p.add_argument("--tube-rho", type=float, default=0.4)
    p.add_argument("--trigger-patience", type=int, default=2)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--repair-horizon", type=int, default=0)
    p.add_argument("--max-repairs-per-stage", type=int, default=2)
    p.add_argument(
        "--subgoal-source", choices=["pred", "oracle"], default="pred",
        help="pred = high-level MSE-only output; oracle = dataset t+25/50/75",
    )
    p.add_argument(
        "--starts-file",
        default=str(
            EXPDIR / "starts/cube_n100_val5_max100_mindist08.json"
        ),
    )
    p.add_argument(
        "--high-dir",
        default=str(ROOT / "high_pre/runs/high_mlp_mse"),
    )
    p.add_argument(
        "--proposal",
        default=str(
            ROOT / "low_level/checkpoints/cube/proposal.pt"
        ),
    )
    p.add_argument(
        "--output-dir",
        default=str(EXPDIR / "results/cube_hier_n100_thr8"),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--solver-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device(args.device)
    spec = get_spec(args.dataset)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    starts_data = json.loads(Path(args.starts_file).read_text())
    rows = np.asarray(starts_data["rows"], dtype=np.int64)[: args.num_eval]
    episodes = np.asarray(starts_data["episodes"], dtype=np.int64)[: args.num_eval]
    starts = np.asarray(starts_data["starts"], dtype=np.int64)[: args.num_eval]
    if len(rows) != args.num_eval:
        raise ValueError(
            f"starts file has {len(rows)} rows, requested {args.num_eval}"
        )
    if args.goal_offset != 100:
        raise ValueError("this hierarchical evaluation requires offset=100")

    high_split = json.loads(
        (Path(args.high_dir) / "split.json").read_text()
    )
    high_val_eps = set(int(x) for x in high_split["val_episodes"])
    heldout = check_heldout(spec, high_val_eps, episodes)
    if not heldout["starts_all_in_high_val"]:
        raise ValueError("evaluation starts are not all in high-level held-out episodes")
    if not heldout["high_val_equals_low_val"]:
        raise ValueError("high/low held-out episode splits do not match")

    # --- high-level subgoals from precomputed embeddings ---
    emb = np.load(spec.embeddings_path)["embeddings"].astype(np.float32)
    zt_raw = emb[rows]
    zg_raw = emb[rows + args.goal_offset]
    high, mu, sigma, high_ckpt = load_high(Path(args.high_dir), device)
    zt_n = torch.from_numpy((zt_raw - mu) / sigma)
    zg_n = torch.from_numpy((zg_raw - mu) / sigma)
    with torch.no_grad():
        pred_n = high(zt_n.to(device), zg_n.to(device)).float().cpu().numpy()
    pred_subgoals = pred_n * sigma + mu  # (N, 3, D), raw
    if args.subgoal_source == "oracle":
        subgoals = np.stack([
            emb[rows + 25], emb[rows + 50], emb[rows + 75]
        ], axis=1)
    else:
        subgoals = pred_subgoals
    clean_subgoals = subgoals.copy()
    subgoals = perturb_subgoals(
        clean_subgoals, args.noise_radius, args.noise_seed
    )

    # --- low-level model / proposal ---
    model = load_lewm(spec.checkpoint, device=str(device))
    model.eval()
    model.requires_grad_(False)
    proposal = load_proposal(args.proposal, device=device)
    meta = proposal_metadata(args.proposal)
    if int(meta.get("context_dim", -1)) != 0:
        raise ValueError(f"expected context_dim=0, got {meta.get('context_dim')}")

    dataset = swm.data.HDF5Dataset(
        spec.dataset_name, keys_to_cache=spec.cache_keys
    )
    action_scaler = build_process(dataset, ["action"])["action"]
    tf = build_img_transform(224)

    n = len(rows)
    world = swm.World(
        env_name=spec.env_name,
        num_envs=n,
        max_episode_steps=2 * max(args.eval_budget, args.goal_offset) + 5,
        image_shape=(224, 224),
        **dict(spec.world_kwargs),
    )

    config = PlanConfig(
        horizon=5, receding_horizon=5, action_block=5, warm_start=False
    )
    solver = LatentStartSolver(
        model=model,
        proposal=proposal,
        action_mean=np.asarray(meta["action_mean"], dtype=np.float32),
        action_std=np.asarray(meta["action_std"], dtype=np.float32),
        candidates=spec.candidates,
        device=device,
        batch_size=args.solver_batch_size,
        seed=args.seed,
    )
    solver.configure(
        action_space=world.envs.action_space, n_envs=n, config=config
    )

    # --- four plans in one batch: [z_t, g1, g2, g3] -> [g1, g2, g3, z_g] ---
    start_lat = np.stack(
        [zt_raw, subgoals[:, 0], subgoals[:, 1], subgoals[:, 2]], axis=1
    ).reshape(-1, zt_raw.shape[1])
    goal_lat = np.stack(
        [subgoals[:, 0], subgoals[:, 1], subgoals[:, 2], zg_raw], axis=1
    ).reshape(-1, zt_raw.shape[1])
    t0 = time.perf_counter()
    plan_out = solver.solve_latents(start_lat, goal_lat)
    plan_s = time.perf_counter() - t0
    norm_actions = plan_out["actions"].numpy()  # (4N, 5, 25)
    plan_len = spec.horizon * spec.action_block
    raw_actions = norm_actions.reshape(-1, plan_len, spec.action_dim)
    raw_actions = action_scaler.inverse_transform(
        raw_actions.reshape(-1, spec.action_dim)
    ).reshape(n, 4, plan_len, spec.action_dim)
    raw_actions = raw_actions.astype(np.float32)

    reference_latents = None
    repair_solver = None
    if args.monitor_mode == "latent_tube":
        if args.repair_horizon <= 0 or args.repair_horizon % spec.action_block != 0:
            raise ValueError("repair_horizon must be a positive multiple of action_block")
        starts_lat = start_lat.reshape(n, 4, -1)
        norm_blocks = action_scaler.transform(
            raw_actions.reshape(-1, spec.action_dim)
        ).reshape(
            n, 4, spec.horizon, spec.action_block * spec.action_dim
        ).astype(np.float32)
        refs = []
        for stage in range(4):
            refs.append(
                rollout_latents(
                    model,
                    torch.as_tensor(starts_lat[:, stage], device=device),
                    torch.as_tensor(norm_blocks[:, stage], device=device),
                ).cpu().numpy()
            )
        reference_latents = np.stack(refs, axis=1)
        blocks = args.repair_horizon // spec.action_block
        repair_config = PlanConfig(
            horizon=blocks, receding_horizon=blocks,
            action_block=spec.action_block, warm_start=False,
        )
        repair_solver = LatentStartSolver(
            model=model,
            proposal=proposal,
            action_mean=np.asarray(meta["action_mean"], dtype=np.float32),
            action_std=np.asarray(meta["action_std"], dtype=np.float32),
            candidates=spec.candidates,
            device=device,
            batch_size=args.solver_batch_size,
            seed=args.seed,
        )
        repair_solver.configure(
            action_space=world.envs.action_space,
            n_envs=n,
            config=repair_config,
        )

    policy = HierarchicalPolicy(
        model=model,
        plans=raw_actions,
        subgoals=subgoals,
        goal=zg_raw,
        threshold=args.threshold,
        transform={"pixels": tf, "goal": tf},
        device=device,
        reference_latents=reference_latents,
        repair_solver=repair_solver,
        action_scaler=action_scaler,
        tube_rho=args.tube_rho,
        trigger_patience=args.trigger_patience,
        warmup_steps=args.warmup_steps,
        repair_horizon=args.repair_horizon,
        max_repairs_per_stage=args.max_repairs_per_stage,
    )

    t0 = time.perf_counter()
    try:
        result = run_hierarchical(
            world=world,
            policy=policy,
            dataset=dataset,
            episodes=episodes.tolist(),
            starts=starts.tolist(),
            goal_offset=args.goal_offset,
            eval_budget=args.eval_budget,
            callables=spec.callables,
            output_dir=outdir,
        )
    finally:
        world.close()
    wall_s = time.perf_counter() - t0

    summary = summarize(result, n, plan_s, wall_s)
    payload = {
        "dataset": spec.name,
        "method": (
            f"hierarchical_no_physical_mse_high"
            f"_noise_r{args.noise_radius:g}"
            f"_repair_h{args.repair_horizon:g}"
            if args.subgoal_source == "pred"
            else f"hierarchical_no_physical_oracle"
            f"_noise_r{args.noise_radius:g}"
            f"_repair_h{args.repair_horizon:g}"
        ),
        "protocol": {
            "goal_offset": args.goal_offset,
            "eval_budget": args.eval_budget,
            "segment_plan_len": plan_len,
            "num_segments": 4,
            "threshold": args.threshold,
            "threshold_space": "raw latent L2",
            "subgoal_noise_radius": args.noise_radius,
            "subgoal_noise_seed": args.noise_seed,
            "subgoal_noise_target": "g1,g2,g3 (z_g unchanged)",
            "monitor_mode": args.monitor_mode,
            "tube_rho": args.tube_rho,
            "trigger_patience": args.trigger_patience,
            "warmup_steps": args.warmup_steps,
            "repair_horizon": args.repair_horizon,
            "max_repairs_per_stage": args.max_repairs_per_stage,
            "on_miss": "advance_next_segment",
            "final_success": "environment terminated",
            "high_level": (
                "MSE-only" if args.subgoal_source == "pred" else "oracle"
            ),
            "subgoal_source": args.subgoal_source,
            "low_level": "no_physical_state LEAP",
            "planning": "four segments precomputed in one solver batch",
            "heldout_check": heldout,
            "start_filter": {
                "min_block_goal_distance": starts_data.get(
                    "min_block_goal_distance"
                ),
                "n_rejected_goal": starts_data.get("n_rejected_goal"),
            },
        },
        "models": {
            "high_dir": str(args.high_dir),
            "high_best_epoch": int(high_ckpt["epoch"]) + 1,
            "proposal": str(args.proposal),
            "proposal_metadata": {
                "input_dim": int(meta["input_dim"]),
                "latent_dim": int(meta["latent_dim"]),
                "context_dim": int(meta["context_dim"]),
                "hidden": int(meta["hidden"]),
            },
        },
        "starts_file": str(args.starts_file),
        "starts": starts.tolist(),
        "episodes": episodes.tolist(),
        "summary": summary,
        "plan_s": float(plan_s),
        "wall_s": float(wall_s),
        "episode_records": result["episodes"],
    }
    (outdir / "metrics.json").write_text(json.dumps(payload, indent=2))
    np.savez(
        outdir / "predictions.npz",
        rows=rows,
        episodes=episodes,
        starts=starts,
        z_t=zt_raw,
        z_g=zg_raw,
        subgoals=subgoals,
        clean_subgoals=clean_subgoals,
        pred_subgoals=pred_subgoals,
        actions=raw_actions,
    )
    fields = [
        "index", "episode", "start", "success", "steps",
        "total_action_steps", "stage_steps", "subgoal_reached",
        "subgoal_miss", "reach_steps", "reach_distance",
        "stage_start_steps", "stage_end_steps", "stage_end_distance",
    ]
    with open(outdir / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for rec in result["episodes"]:
            row = {k: rec.get(k) for k in fields}
            for k in (
                "stage_steps", "subgoal_reached", "subgoal_miss",
                "reach_steps", "reach_distance", "stage_start_steps",
                "stage_end_steps", "stage_end_distance",
            ):
                row[k] = json.dumps(row[k])
            w.writerow(row)
    print(json.dumps({
        "dataset": spec.name,
        "success_rate": summary["success_rate"],
        "successes": summary["successes"],
        "num_eval": n,
        "steps_per_task": round(summary["steps_per_task"], 2),
        "subgoal_reach_rate": [round(x, 4) for x in summary["subgoal_reach_rate"]],
        "subgoal_miss_rate": [round(x, 4) for x in summary["subgoal_miss_rate"]],
        "stage_steps_mean": [round(x, 2) for x in summary["stage_steps_mean"]],
        "plan_time_s": round(summary["plan_time_s"], 3),
        "wall_s": round(summary["wall_s"], 3),
    }, indent=2))
    print(f"saved {outdir}")


if __name__ == "__main__":
    main()
