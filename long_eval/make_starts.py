#!/usr/bin/env python
"""Build held-out starts for long-horizon Cube evaluation.

Same rules as the old no-physical-state start generator, with one extra
filter required for offset=100: the cube must not already be within the
environment success radius of its goal at the start.  Otherwise the episode
terminates after one step and the hierarchical planner is never exercised.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/zr/YCB/LEAP")
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import hdf5plugin  # noqa: F401,E402
import numpy as np  # noqa: E402

from leap.config import get_spec  # noqa: E402
from leap.data import (  # noqa: E402
    build_valid_mask,
    episode_metadata,
    split_episodes,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-eval", type=int, default=100)
    p.add_argument("--offset", type=int, default=100)
    p.add_argument("--min-block-goal-distance", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    spec = get_spec("cube")
    ep_idx, step_idx, ep_len, actions = episode_metadata(spec.h5_path)
    valid = build_valid_mask(
        ep_idx, step_idx, ep_len, actions,
        goal_offset=spec.goal_offset, plan_len=spec.plan_len,
    )
    _, val_rows = split_episodes(
        ep_idx, valid, val_fraction=0.05, seed=args.seed
    )
    val_eps = np.unique(ep_idx[val_rows])
    val_mask = np.isin(ep_idx, val_eps)

    n = len(ep_idx)
    offset = args.offset
    goal_rows = np.arange(n, dtype=np.int64) + offset
    in_range = goal_rows < n
    eval_valid = np.zeros(n, dtype=bool)
    eval_valid[in_range] = (
        step_idx[in_range] + offset < ep_len[ep_idx[in_range]]
    )
    same_episode = np.zeros(n, dtype=bool)
    contiguous = np.zeros(n, dtype=bool)
    same_episode[in_range] = ep_idx[goal_rows[in_range]] == ep_idx[in_range]
    contiguous[in_range] = (
        step_idx[goal_rows[in_range]] == step_idx[in_range] + offset
    )
    eval_valid &= same_episode & contiguous

    # Reject any segment with abnormal single-step state jumps.
    jump_ok = np.ones(n, dtype=bool)
    max_jump_all = np.zeros(n, dtype=np.float64)
    with h5py.File(spec.h5_path, "r") as f:
        for key, threshold in (("qpos", 2.0), ("privileged_block_0_pos", 0.5)):
            state = f[key][:].astype(np.float64)
            if state.ndim > 2:
                state = state.reshape(len(state), -1)
            d_all = np.linalg.norm(np.diff(state, axis=0), axis=1)
            max_jump = np.zeros(n, dtype=np.float64)
            for s in range(1, offset + 1):
                max_jump[: n - s] = np.maximum(
                    max_jump[: n - s], d_all[s - 1:n - 1]
                )
            jump_ok &= max_jump <= threshold
            max_jump_all = np.maximum(max_jump_all, max_jump)
        block = f["privileged_block_0_pos"][:].astype(np.float64)
    eval_valid &= jump_ok

    block_dist = np.full(n, np.inf, dtype=np.float64)
    block_dist[in_range] = np.linalg.norm(
        block[in_range] - block[goal_rows[in_range]], axis=1
    )
    not_at_goal = block_dist > args.min_block_goal_distance
    n_before_goal = int((eval_valid & val_mask).sum())
    n_rejected_goal = int((eval_valid & val_mask & ~not_at_goal).sum())
    n_rejected_jump = int(
        (eval_valid & val_mask & ~jump_ok).sum()
    )
    eval_valid &= not_at_goal

    cand = np.flatnonzero(eval_valid & val_mask)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(cand)
    picked = cand[: args.num_eval]
    if len(picked) < args.num_eval:
        raise RuntimeError(
            f"only {len(picked)} starts after goal-distance filter, "
            f"requested {args.num_eval}"
        )
    picked = np.sort(picked)

    out = {
        "dataset": spec.name,
        "num_eval": args.num_eval,
        "max_offset": offset,
        "seed": args.seed,
        "min_block_goal_distance": args.min_block_goal_distance,
        "rows": picked.tolist(),
        "episodes": ep_idx[picked].tolist(),
        "starts": step_idx[picked].tolist(),
        "source": ["val_episode"] * len(picked),
        "n_unique_episodes": int(len(np.unique(ep_idx[picked]))),
        "n_val_episode_rows": int(len(picked)),
        "n_fallback_rows": 0,
        "n_boundary_valid": int(n_before_goal),
        "n_rejected_jump": n_rejected_jump,
        "n_rejected_goal": n_rejected_goal,
        "max_jump_selected": float(max_jump_all[picked].max()),
        "min_selected_block_goal_distance": float(block_dist[picked].min()),
        "median_selected_block_goal_distance": float(
            np.median(block_dist[picked])
        ),
    }
    output = Path(args.output or (
        ROOT / "long_eval/starts/cube_n100_val5_max100_mindist08.json"
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "n": len(picked),
        "unique_episodes": out["n_unique_episodes"],
        "min_selected_block_goal_distance": round(
            out["min_selected_block_goal_distance"], 4
        ),
        "median_selected_block_goal_distance": round(
            out["median_selected_block_goal_distance"], 4
        ),
        "rejected_goal": out["n_rejected_goal"],
        "saved": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
