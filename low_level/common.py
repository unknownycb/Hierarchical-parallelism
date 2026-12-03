"""Shared code for the no-physical-state LEAP ablation.

Removed relative to the main LEAP pipeline:
  * proposal context  (proprio / observation)
  * descriptor decoder (z -> y)
  * terminal energy    (E_terminal)

Kept:
  * LeWM encoder + predictor (frozen)
  * proposal initialized from z_t, z_g only
  * latent-only energy C_latent
  * L-BFGS, projection, candidate selection, receding horizon
  * goal image, action bounds, success criterion
"""

from __future__ import annotations

import time

import numpy as np
import torch

from leap.data import (
    _sample_rows,
    build_valid_mask,
    episode_metadata,
    make_proposal_samples,
    split_episodes,
)
from leap.solver import LEAPSolver

ALLOWED_INFO_KEYS = {"pixels", "goal", "terminated", "truncated", "_needs_flush"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_no_context_dataset(spec, max_samples: int = 100000, seed: int = 42):
    """Proposal dataset with inputs (z_t, z_g) only.

    Mirrors leap.data.build_proposal_dataset, with all context / decoder
    construction removed.
    """
    ep_idx, step_idx, ep_len, actions = episode_metadata(spec.h5_path)
    emb = np.load(spec.embeddings_path, mmap_mode="r")["embeddings"]
    if emb.shape[0] != len(actions):
        raise ValueError("embedding rows do not match HDF5 rows")

    valid = build_valid_mask(
        ep_idx, step_idx, ep_len, actions,
        goal_offset=spec.goal_offset, plan_len=spec.plan_len,
    )
    if valid.any():
        finite_emb = np.isfinite(emb[np.flatnonzero(valid)]).all(axis=1)
        tmp = np.zeros_like(valid)
        tmp[np.flatnonzero(valid)] = finite_emb
        valid &= tmp

    train_rows, val_rows = split_episodes(
        ep_idx, valid, val_fraction=0.05, seed=seed
    )
    rng = np.random.default_rng(seed)
    train_limit = max_samples
    val_limit = None
    if max_samples is not None:
        val_limit = max(1, int(round(max_samples * 0.05 / 0.95)))
    train_rows = _sample_rows(train_rows, train_limit, rng)
    val_rows = _sample_rows(val_rows, val_limit, rng)

    finite_actions = actions[np.isfinite(actions).all(axis=1)]
    action_mean = finite_actions.mean(axis=0).astype(np.float32)
    action_std = finite_actions.std(axis=0).astype(np.float32)
    action_std[action_std < 1e-6] = 1.0
    target_mean = np.tile(action_mean, spec.action_block)
    target_std = np.tile(action_std, spec.action_block)

    out = {
        "action_mean": action_mean,
        "action_std": action_std,
    }
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        z_t, z_g, targets = make_proposal_samples(
            emb, actions, ep_idx, step_idx, ep_len, rows,
            goal_offset=spec.goal_offset, plan_len=spec.plan_len,
            horizon=spec.horizon, action_block=spec.action_block,
        )
        out[split] = {
            "z_t": z_t,
            "z_g": z_g,
            "actions": ((targets - target_mean) / target_std).astype(np.float32),
            "episode_ids": ep_idx[rows],
        }
    return out


# ---------------------------------------------------------------------------
# Latent-only solver
# ---------------------------------------------------------------------------

class LatentOnlySolver(LEAPSolver):
    """LEAP with the terminal descriptor term and decoder removed."""

    def __init__(
        self,
        model,
        proposal,
        action_mean,
        action_std,
        candidates,
        device,
        batch_size: int = 8,
        seed: int = 42,
    ):
        super().__init__(
            model=model,
            proposal=proposal,
            decoder=torch.nn.Identity(),
            descriptor_mean=np.zeros(1, dtype=np.float32),
            descriptor_std=np.ones(1, dtype=np.float32),
            descriptor_key="__unused__",
            candidates=candidates,
            context_key=None,
            context_mean=None,
            context_std=None,
            action_mean=action_mean,
            action_std=action_std,
            device=device,
            batch_size=batch_size,
            lambda_s=0.0,
            terminal_window=1,
            seed=seed,
        )

    def _goal_descriptor(self, info_dict):
        # Never read any physical goal key; the value is ignored by _energy.
        b = len(next(iter(info_dict.values())))
        return torch.zeros((b, 1), device=self.device)

    def _energy(self, predicted, goal_latent, goal_descriptor):
        # C_latent only.
        return ((predicted[:, :, -1, :] - goal_latent[:, None, :]) ** 2).sum(-1)


class ProposalOnlySolver(LatentOnlySolver):
    """No L-BFGS: execute the projected proposal center directly."""

    def _solve_batch(self, info_dict):
        z_t, z_g = self._encode(info_dict)
        context_t, context_g = self._proposal_context(info_dict)
        with torch.no_grad():
            actions = self.proposal(z_t, z_g, context_t, context_g)
            actions = torch.max(
                torch.min(actions, self.action_high[0, 0]),
                self.action_low[0, 0],
            )
        costs = torch.zeros((actions.shape[0], 1), device=self.device)
        return actions.detach(), costs


# ---------------------------------------------------------------------------
# Execution tracking
# ---------------------------------------------------------------------------

def _sync(device) -> None:
    if getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize()


class StepRecorder:
    def __init__(self, num_envs: int, max_steps: int):
        self.num_envs = int(num_envs)
        self.max_steps = int(max_steps)
        self.active = np.ones(self.num_envs, dtype=bool)
        self.successes = np.zeros(self.num_envs, dtype=bool)
        self.done_steps = np.full(self.num_envs, -1, dtype=np.int64)
        self.step_idx = 0

    def record_step_end(self, terminateds, truncateds) -> None:
        term = np.asarray(terminateds, dtype=bool).reshape(-1)
        trunc = np.asarray(truncateds, dtype=bool).reshape(-1)
        done = self.active & (term | trunc)
        self.successes |= self.active & term
        self.done_steps[done] = self.step_idx + 1
        self.active &= ~done
        self.step_idx += 1

    def episode_lengths(self) -> np.ndarray:
        lengths = np.where(self.done_steps >= 0, self.done_steps, self.step_idx)
        return np.minimum(lengths, self.max_steps)


class PlanTracker:
    def __init__(self, num_envs: int):
        self.num_envs = int(num_envs)
        self.plans = np.zeros(self.num_envs, dtype=np.int64)
        self.last_step = np.full(self.num_envs, -1, dtype=np.int64)
        self.steps_between: list[int] = []
        self.events: list[dict] = []

    def register(self, step: int, env_indices, dt: float, solver_dt=None) -> None:
        idx = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return
        self.events.append({
            "step": int(step),
            "n_envs": int(idx.size),
            "time_s": float(dt),
            "solver_time_s": (float(solver_dt) if solver_dt is not None else None),
        })
        for i in idx:
            self.plans[i] += 1
            if self.last_step[i] >= 0:
                self.steps_between.append(int(step - self.last_step[i]))
            self.last_step[i] = int(step)

    def finalize(self, episode_lengths) -> None:
        for i in range(self.num_envs):
            if self.last_step[i] >= 0:
                self.steps_between.append(
                    int(episode_lengths[i] - self.last_step[i])
                )


def instrument_policy(policy, solver, tracker, recorder, device):
    """Filter info to vision-only keys and record real solver calls."""
    original = policy.get_action

    def timed_get_action(info_dict, **kwargs):
        clean = {k: v for k, v in info_dict.items() if k in ALLOWED_INFO_KEYS}
        n_before = len(getattr(solver, "solve_times", []))
        _sync(device)
        t0 = time.perf_counter()
        out = original(clean, **kwargs)
        _sync(device)
        dt = time.perf_counter() - t0
        times = getattr(solver, "solve_times", [])
        if len(times) > n_before:
            idx = np.where(recorder.active)[0]
            tracker.register(
                recorder.step_idx, idx, dt, float(sum(times[n_before:]))
            )
        return out

    policy.get_action = timed_get_action


def instrument_env(world, recorder, env_times, device):
    original = world.envs.step

    def timed_step(actions, *args, **kwargs):
        _sync(device)
        t0 = time.perf_counter()
        out = original(actions, *args, **kwargs)
        _sync(device)
        env_times.append(time.perf_counter() - t0)
        recorder.record_step_end(out[2], out[3])
        return out

    world.envs.step = timed_step
