#!/usr/bin/env python
"""Render flat no-physical LEAP success/failure videos vs expert actions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("STABLEWM_HOME", "/root/.stable-wm")

ROOT = Path("/zr/YCB/LEAP")
for p in (
    ROOT,
    ROOT / "long_eval",
    ROOT / "low_level",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import stable_worldmodel as swm
from stable_worldmodel import PlanConfig
from stable_worldmodel.policy import WorldModelPolicy

from common import LatentOnlySolver
from leap.config import get_spec
from leap.train import load_proposal, proposal_metadata
from leap.utils import build_img_transform, build_process, load_lewm
from make_videos import make_video

H5 = "/root/.stable-wm/datasets/cube_single_expert.h5"
FLAT = ROOT / "long_eval/results/flat_n100"
MAIN = ROOT / "long_eval/results/cube_hier_n100_thr8"


class RecordingPolicy:
    """Wrap a WorldModelPolicy and record raw frames/actions each step."""

    def __init__(self, inner):
        self.inner = inner
        self.frames = []
        self.actions = []
        self.n_envs = None

    def set_env(self, env):
        self.inner.set_env(env)
        self.env = env
        self.n_envs = int(env.num_envs)

    @staticmethod
    def _frames(info):
        x = info["pixels"]
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        return x[:, 0] if x.ndim == 5 else x

    def get_action(self, info, **kwargs):
        self.frames.append(self._frames(info).copy())
        action = self.inner.get_action(info, **kwargs)
        self.actions.append(np.asarray(action).copy())
        return action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indices", default="60,49,0,2")
    p.add_argument("--out", default=str(FLAT / "videos"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    flat = json.loads((FLAT / "metrics.json").read_text())
    indices = [int(x) for x in args.indices.split(",") if x.strip()]
    episodes = np.asarray(flat["episodes"], dtype=np.int64)[indices]
    starts = np.asarray(flat["starts"], dtype=np.int64)[indices]
    flat_steps = np.asarray(flat["episode_steps"], dtype=np.int64)[indices]
    # In this flat run all failures ran exactly to the 100-step budget.
    inferred_success = flat_steps < 100

    spec = get_spec("cube")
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
    process = build_process(dataset, ["action"])
    tf = build_img_transform(224)
    n = len(indices)
    world = swm.World(
        env_name=spec.env_name,
        num_envs=n,
        max_episode_steps=205,
        image_shape=(224, 224),
        **dict(spec.world_kwargs),
    )
    solver = LatentOnlySolver(
        model=model,
        proposal=proposal,
        action_mean=np.asarray(meta["action_mean"], dtype=np.float32),
        action_std=np.asarray(meta["action_std"], dtype=np.float32),
        candidates=spec.candidates,
        device=device,
        batch_size=8,
        seed=42,
    )
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(
            horizon=5, receding_horizon=5, action_block=5, warm_start=False
        ),
        process=process,
        transform={"pixels": tf, "goal": tf},
    )
    recorder = RecordingPolicy(policy)
    world.set_policy(recorder)
    result = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes.tolist(),
        start_steps=starts.tolist(),
        goal_offset=100,
        eval_budget=100,
        callables=spec.callables,
    )
    world.close()

    successes = np.asarray(result["episode_successes"], dtype=bool)
    frames_np = recorder.frames  # list of (N,H,W,3), including initial
    actions_np = recorder.actions  # list of (N,A)

    with h5py.File(H5, "r") as f:
        for j, idx in enumerate(indices):
            row = int(flat["starts"][idx])  # global dataset row from starts file
            # starts in flat metrics are step_idx within episode; use rows file.
            starts_file = json.loads(
                (ROOT / "long_eval/starts/cube_n100_val5_max100_mindist08.json").read_text()
            )
            row = int(starts_file["rows"][idx])
            expert_frames = np.stack([
                np.asarray(f["pixels"][row + t]) for t in range(101)
            ])
            expert_actions = np.asarray(f["action"][row:row + 100])
            rec = {
                "episode": int(episodes[j]),
                "start": int(starts[j]),
                "success": bool(successes[j]),
            }
            label = "flat success" if successes[j] else "flat failure"
            actual_frames = [frames[j] for frames in frames_np]
            actual_actions = [actions[j] for actions in actions_np]
            # Remove duplicate frames after an env has terminated.
            m = min(int(flat_steps[j]) + 1, len(actual_frames))
            actual_frames = actual_frames[:m]
            actual_actions = actual_actions[:max(0, m - 1)]
            name = (
                f"{label.replace(' ', '_')}_task{idx:03d}_"
                f"ep{rec['episode']}_t{rec['start']}.mp4"
            )
            make_video(
                out / name,
                label,
                rec,
                actual_frames,
                actual_actions,
                [],
                expert_frames,
                expert_actions,
                fps=args.fps,
                exec_label="flat LEAP execution",
            )
            print("saved", out / name)

    (out / "video_manifest.json").write_text(json.dumps({
        "indices": indices,
        "tasks": [
            {
                "index": int(indices[j]),
                "episode": int(episodes[j]),
                "start": int(starts[j]),
                "inferred_success": bool(inferred_success[j]),
                "run_success": bool(successes[j]),
                "steps": int(flat_steps[j]),
            }
            for j in range(n)
        ],
        "note": "flat policy replans every 25 steps; expert actions are dataset actions",
    }, indent=2))


if __name__ == "__main__":
    main()
