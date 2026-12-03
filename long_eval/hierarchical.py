"""Hierarchical long-horizon planning with predicted latent subgoals.

High level:
    z_t, z_g -> (g1, g2, g3) with the MSE-only predictor.

Low level:
    no-physical-state LEAP, four 25-step plans computed in one batch:
        z_t -> g1, g1 -> g2, g2 -> g3, g3 -> z_g

Execution:
    Run the four open-loop segments in order.  For g1..g3, advance early
    when ||z_current - g_i|| < threshold.  The last segment is never
    judged by latent distance; success is the environment's default
    terminated signal.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/zr/YCB/LEAP")
for _p in (ROOT, ROOT / "low_level"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import LatentOnlySolver  # noqa: E402
from stable_worldmodel.policy import BasePolicy  # noqa: E402


# ---------------------------------------------------------------------------
# Low-level latent-start LEAP
# ---------------------------------------------------------------------------

class LatentStartSolver(LatentOnlySolver):
    """No-physical LEAP that can plan from arbitrary latent starts.

    ``LatentOnlySolver`` starts from ``info["pixels"]``.  Hierarchical
    planning needs stages 2-4 to start from predicted latents, so this
    subclass exposes the same L-BFGS/proposal machinery over ``(z_t, z_g)``
    directly.
    """

    def _rollout_latents(
        self, z_t: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        if (
            hasattr(self.model, "action_encoder")
            and hasattr(self.model, "predict")
        ):
            b, s, h, d_a = actions.shape
            hs = int(getattr(self.model.predictor, "num_frames", 3))
            z_flat = z_t[:, None, :].expand(b, s, -1).reshape(b * s, 1, -1)
            emb_list = [z_flat[:, 0, :]]
            act_list = []
            for t in range(h):
                block = actions[:, :, t, :].reshape(b * s, 1, d_a)
                act_emb = self.model.action_encoder(block)
                act_list.append(act_emb[:, -1, :])
                emb_trunc = torch.stack(emb_list[-hs:], dim=1)
                act_trunc = torch.stack(act_list[-hs:], dim=1)
                next_z = self.model.predict(emb_trunc, act_trunc)[:, -1, :]
                emb_list.append(next_z)
            pred = torch.stack(emb_list, dim=1).reshape(b, s, h + 1, -1)
            return pred
        return self.model.rollout({}, actions)["predicted_emb"]

    def _solve_latents_batch(
        self, z_t: torch.Tensor, z_g: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidates = self._initial_candidates(z_t, z_g).detach()
        zero_desc = torch.zeros(
            (z_t.shape[0], 1), dtype=z_t.dtype, device=self.device
        )

        for k in range(self.candidates):
            variable = candidates[:, k].clone().detach().requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [variable],
                lr=self.lr,
                max_iter=self.max_iter,
                history_size=self.history_size,
                tolerance_grad=self.tolerance_grad,
                tolerance_change=self.tolerance_change,
                line_search_fn="strong_wolfe",
            )

            def closure():
                optimizer.zero_grad(set_to_none=True)
                pred = self._rollout_latents(z_t, variable.unsqueeze(1))
                energy = self._energy(pred, z_g, zero_desc)
                loss = energy.mean()
                if not torch.isfinite(loss):
                    return loss
                loss.backward()
                return loss

            try:
                optimizer.step(closure)
            except Exception as exc:  # L-BFGS can fail on a bad model/step
                self.last_solver_error = repr(exc)
            with torch.no_grad():
                candidates[:, k] = torch.max(
                    torch.min(variable, self.action_high[0, 0]),
                    self.action_low[0, 0],
                )

        with torch.no_grad():
            energies = []
            for k in range(self.candidates):
                pred = self._rollout_latents(z_t, candidates[:, k].unsqueeze(1))
                energies.append(self._energy(pred, z_g, zero_desc))
            costs = torch.cat(energies, dim=1)
            safe = torch.where(
                torch.isfinite(costs), costs,
                torch.full_like(costs, float("inf")),
            )
            finite_any = torch.isfinite(costs).any(dim=1)
            best_k = safe.argmin(dim=1)
            row = torch.arange(costs.shape[0], device=self.device)
            best = candidates[row, best_k]
            raw_center = self.proposal(z_t, z_g)
            fallback = torch.where(
                torch.isfinite(raw_center),
                torch.max(
                    torch.min(raw_center, self.action_high[0, 0]),
                    self.action_low[0, 0],
                ),
                torch.zeros_like(raw_center),
            )
            best = torch.where(finite_any[:, None, None], best, fallback)
        return best.detach(), costs.detach()

    def solve_latents(
        self, z_t: torch.Tensor | np.ndarray, z_g: torch.Tensor | np.ndarray
    ) -> dict:
        """Plan from raw latent starts to raw latent goals.

        Returns normalized action blocks ``(M, horizon, action_block * A)``.
        """
        if not self._configured:
            raise RuntimeError("LatentStartSolver.configure() must be called first")
        started = time.perf_counter()
        z_t = torch.as_tensor(z_t, dtype=torch.float32, device=self.device)
        z_g = torch.as_tensor(z_g, dtype=torch.float32, device=self.device)
        if z_t.ndim != 2 or z_g.ndim != 2:
            raise ValueError("z_t and z_g must be (M, latent_dim)")
        if z_t.shape != z_g.shape:
            raise ValueError("z_t and z_g must have the same shape")

        actions, costs = [], []
        batch_size = max(1, self.batch_size)
        for start in range(0, len(z_t), batch_size):
            end = min(start + batch_size, len(z_t))
            a, c = self._solve_latents_batch(z_t[start:end], z_g[start:end])
            actions.append(a.cpu())
            costs.append(c.cpu())
        self.solve_times.append(time.perf_counter() - started)
        return {
            "actions": torch.cat(actions, dim=0),
            "cost": torch.cat(costs, dim=0),
            "solve_times": list(self.solve_times),
        }




def perturb_subgoals(
    subgoals: np.ndarray, radius: float, seed: int = 2026
) -> np.ndarray:
    """Perturb each predicted subgoal by a fixed raw-L2 radius.

    The perturbation direction is deterministic for a given (task, stage)
    and is shared across noise-radius experiments, so the four runs are
    paired.
    """
    subgoals = np.asarray(subgoals, dtype=np.float32)
    radius = float(radius)
    if radius <= 0:
        return subgoals.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=subgoals.shape).astype(np.float32)
    norm = np.linalg.norm(noise, axis=-1, keepdims=True)
    norm[norm < 1e-8] = 1.0
    noise /= norm
    return (subgoals + radius * noise).astype(np.float32)

# ---------------------------------------------------------------------------
# Execution policy / stage state machine
# ---------------------------------------------------------------------------

@torch.no_grad()
def rollout_latents(
    model: torch.nn.Module, z_start: torch.Tensor, actions: torch.Tensor
) -> torch.Tensor:
    """Roll out normalized actions from raw latents; return (B, H+1, D)."""
    if z_start.ndim != 2 or actions.ndim != 3:
        raise ValueError("z_start must be (B,D), actions (B,H,A)")
    device = z_start.device
    b, h, _ = actions.shape
    hs = int(getattr(model.predictor, "num_frames", 3))
    emb = [z_start]
    acts = []
    for t in range(h):
        block = actions[:, t:t + 1, :].reshape(b, 1, -1)
        a = model.action_encoder(block)[:, -1, :]
        acts.append(a)
        emb_trunc = torch.stack(emb[-hs:], dim=1)
        act_trunc = torch.stack(acts[-hs:], dim=1)
        z_next = model.predict(emb_trunc, act_trunc)[:, -1, :]
        emb.append(z_next)
    return torch.stack(emb, dim=1)


class HierarchicalPolicy(BasePolicy):
    """Execute four precomputed segments and record stage diagnostics.

    ``plans``: raw actions, shape ``(N, 4, 25, action_dim)``.
    ``subgoals``: raw latents, shape ``(N, 3, latent_dim)``.
    ``goal``: raw final latent, shape ``(N, latent_dim)``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        plans: np.ndarray,
        subgoals: np.ndarray,
        goal: np.ndarray,
        threshold: float = 8.0,
        transform: dict | None = None,
        process: dict | None = None,
        device: str | torch.device = "cuda",
        reference_latents: np.ndarray | None = None,
        repair_solver=None,
        action_scaler=None,
        tube_rho: float = 0.4,
        trigger_patience: int = 2,
        warmup_steps: int = 2,
        repair_horizon: int = 0,
        max_repairs_per_stage: int = 2,
    ):
        super().__init__(transform=transform or {}, process=process or {})
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)
        self.device = torch.device(device)
        self.plans = np.asarray(plans, dtype=np.float32)
        self.subgoals = np.asarray(subgoals, dtype=np.float32)
        self.goal = np.asarray(goal, dtype=np.float32)
        if self.plans.ndim != 4 or self.plans.shape[1] != 4:
            raise ValueError("plans must be (N, 4, 25, action_dim)")
        if self.subgoals.shape[1] != 3:
            raise ValueError("subgoals must be (N, 3, latent_dim)")
        self.n_envs = int(self.plans.shape[0])
        self.plan_len = int(self.plans.shape[2])
        self.action_dim = int(self.plans.shape[3])
        if self.plan_len != 25:
            raise ValueError("this evaluation expects 25 actions per segment")
        if self.subgoals.shape[0] != self.n_envs or self.goal.shape[0] != self.n_envs:
            raise ValueError("plans/subgoals/goal batch sizes must match")
        self.threshold = float(threshold)
        self.repair_solver = repair_solver
        self.action_scaler = action_scaler
        self.tube_rho = float(tube_rho)
        self.trigger_patience = int(trigger_patience)
        self.warmup_steps = int(warmup_steps)
        self.repair_horizon = int(repair_horizon)
        self.max_repairs_per_stage = int(max_repairs_per_stage)
        self.reference = None
        self.ref_scale = None
        if reference_latents is not None:
            ref = np.asarray(reference_latents, dtype=np.float32)
            if ref.ndim != 4 or ref.shape[1] != 4:
                raise ValueError("reference_latents must be (N,4,26,D)")
            if ref.shape[0] != self.n_envs:
                raise ValueError("reference_latents batch mismatch")
            self.reference = ref
            self.ref_scale = np.linalg.norm(
                ref[:, :, 1:, :] - ref[:, :, :-1, :], axis=-1
            ).mean(axis=2).astype(np.float32)
            self.monitor_block = max(
                1, self.plan_len // max(1, ref.shape[2] - 1)
            )
        self.monitor_enabled = (
            self.reference is not None
            and self.repair_solver is not None
            and self.action_scaler is not None
            and self.repair_horizon > 0
        )
        self.trigger_streak = np.zeros(self.n_envs, dtype=np.int64)
        self.trigger_count = np.zeros((self.n_envs, 4), dtype=np.int64)
        self.repair_count = np.zeros((self.n_envs, 4), dtype=np.int64)
        self.repair_steps = np.zeros((self.n_envs, 4), dtype=np.int64)
        self.repair_queue = [[] for _ in range(self.n_envs)]
        self.repair_events = [[] for _ in range(self.n_envs)]
        self.repair_plan_times = []
        self.monitor_errors = [
            [[] for _ in range(4)] for _ in range(self.n_envs)
        ]

        self.stage = np.zeros(self.n_envs, dtype=np.int64)
        self.ptr = np.zeros(self.n_envs, dtype=np.int64)
        self.finished = np.zeros(self.n_envs, dtype=bool)
        self.reached = np.zeros((self.n_envs, 3), dtype=bool)
        self.miss = np.zeros((self.n_envs, 3), dtype=bool)
        self.steps = np.zeros((self.n_envs, 4), dtype=np.int64)
        self.stage_start = np.zeros((self.n_envs, 4), dtype=np.int64)
        self.stage_end = np.full((self.n_envs, 4), -1, dtype=np.int64)
        self.reach_step = np.full((self.n_envs, 3), -1, dtype=np.int64)
        self.reach_distance = np.full((self.n_envs, 3), np.nan, dtype=np.float32)
        self.end_distance = np.full((self.n_envs, 4), np.nan, dtype=np.float32)
        self.total_steps = np.zeros(self.n_envs, dtype=np.int64)
        self.distances = [
            [[ ] for _ in range(4)] for _ in range(self.n_envs)
        ]
        self.last_frame: list[np.ndarray | None] = [None] * self.n_envs
        self.reach_frame = [
            [None, None, None] for _ in range(self.n_envs)
        ]
        self.end_frame = [
            [None, None, None, None] for _ in range(self.n_envs)
        ]

    def set_env(self, env) -> None:
        self.env = env
        n = int(getattr(env, "num_envs", 1))
        if n != self.n_envs:
            raise ValueError(f"env has {n} envs, plans have {self.n_envs}")

    @staticmethod
    def _frame_from_info(info: dict, i: int) -> np.ndarray | None:
        if "pixels" not in info:
            return None
        x = info["pixels"]
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        if x.ndim == 5:
            x = x[i, 0]
        elif x.ndim == 4:
            x = x[i]
        else:
            return None
        return np.asarray(x).copy()

    def _encode(self, info: dict) -> np.ndarray:
        pixels = info["pixels"]
        if not torch.is_tensor(pixels):
            pixels = torch.as_tensor(pixels)
        pixels = pixels.to(self.device)
        with torch.no_grad():
            emb = self.model.encode({"pixels": pixels})["emb"]
        if emb.ndim == 3:
            emb = emb[:, -1]
        return emb.detach().cpu().numpy()

    def mark_done(self, done: np.ndarray) -> None:
        done = np.asarray(done, dtype=bool).reshape(-1)
        self.finished |= done

    def _end_stage(self, i: int, stage: int, frame: np.ndarray | None) -> None:
        if stage < 3 and not self.reached[i, stage]:
            self.miss[i, stage] = True
        self.stage_end[i, stage] = int(self.total_steps[i])
        self.end_frame[i][stage] = frame
        if self.distances[i][stage]:
            self.end_distance[i, stage] = float(self.distances[i][stage][-1])

    def get_action(self, info: dict, **kwargs) -> np.ndarray:
        if not hasattr(self, "env"):
            raise RuntimeError("HierarchicalPolicy.set_env() must be called first")
        allowed = {"pixels", "goal", "terminated", "truncated", "_needs_flush"}
        info = {k: v for k, v in info.items() if k in allowed}
        raw_info = info
        info = self._prepare_info(info)
        cur = self._encode(info)
        actions = np.zeros((self.n_envs, self.action_dim), dtype=np.float32)

        for i in range(self.n_envs):
            if self.finished[i]:
                continue
            frame = self._frame_from_info(raw_info, i)
            if frame is not None:
                self.last_frame[i] = frame

            # A repair chunk is a short action sequence generated from the
            # actual current latent; it replaces the next h_eff nominal actions.
            if self.repair_queue[i]:
                stage = int(self.stage[i])
                actions[i] = self.repair_queue[i].pop(0)
                self.steps[i, stage] += 1
                self.repair_steps[i, stage] += 1
                self.total_steps[i] += 1
                continue

            for _ in range(8):
                stage = int(self.stage[i])
                if stage < 3:
                    dist = float(np.linalg.norm(cur[i] - self.subgoals[i, stage]))
                    self.distances[i][stage].append(dist)
                    if dist < self.threshold:
                        self.reached[i, stage] = True
                        self.reach_step[i, stage] = int(self.total_steps[i])
                        self.reach_distance[i, stage] = dist
                        self.reach_frame[i][stage] = frame
                        self.stage[i] = stage + 1
                        self.ptr[i] = 0
                        self.stage_start[i, stage + 1] = int(self.total_steps[i])
                        self.trigger_streak[i] = 0
                        continue
                else:
                    dist = float(np.linalg.norm(cur[i] - self.goal[i]))
                    self.distances[i][3].append(dist)

                if self.ptr[i] >= self.plan_len:
                    self._end_stage(i, stage, frame)
                    if stage >= 3:
                        self.finished[i] = True
                        break
                    self.stage[i] = stage + 1
                    self.ptr[i] = 0
                    self.stage_start[i, stage + 1] = int(self.total_steps[i])
                    self.trigger_streak[i] = 0
                    continue
                break

            stage = int(self.stage[i])
            if self.finished[i] or stage >= 4:
                self.finished[i] = True
                continue

            # General latent-tube monitor.  It compares the actual latent
            # with the reference latent produced by the four parallel plans.
            if (
                self.monitor_enabled
                and self.total_steps[i] >= self.warmup_steps
                and self.repair_count[i, stage] < self.max_repairs_per_stage
                and int(self.ptr[i]) < self.plan_len
                and int(self.ptr[i]) % self.monitor_block == 0
            ):
                ptr = int(self.ptr[i])
                ref_idx = min(
                    ptr // self.monitor_block,
                    self.reference.shape[2] - 1,
                )
                ref = self.reference[i, stage, ref_idx]
                err = float(np.linalg.norm(cur[i] - ref))
                scale = max(float(self.ref_scale[i, stage]), 1e-6)
                tau = self.tube_rho * scale
                self.monitor_errors[i][stage].append(err)
                if err > tau:
                    self.trigger_streak[i] += 1
                else:
                    self.trigger_streak[i] = 0

                if self.trigger_streak[i] >= self.trigger_patience:
                    target = (
                        self.subgoals[i, stage]
                        if stage < 3 else self.goal[i]
                    )
                    h_eff = min(
                        self.repair_horizon, self.plan_len - ptr
                    )
                    t0 = time.perf_counter()
                    try:
                        out = self.repair_solver.solve_latents(
                            cur[i:i + 1], target[None]
                        )
                        norm_actions = out["actions"].numpy().reshape(
                            1, -1, self.action_dim
                        )[0]
                        raw_actions = self.action_scaler.inverse_transform(
                            norm_actions
                        ).reshape(-1, self.action_dim)
                        raw_actions = raw_actions[:h_eff]
                        self.repair_queue[i] = [
                            np.asarray(x, dtype=np.float32)
                            for x in raw_actions
                        ]
                        plan_dt = time.perf_counter() - t0
                        self.repair_plan_times.append(plan_dt)
                        self.trigger_count[i, stage] += 1
                        self.repair_count[i, stage] += 1
                        self.trigger_streak[i] = 0
                        self.ptr[i] = min(self.plan_len, ptr + h_eff)
                        self.repair_events[i].append({
                            "step": int(self.total_steps[i]),
                            "stage": int(stage),
                            "error": err,
                            "threshold": tau,
                            "horizon": int(h_eff),
                            "plan_time_s": plan_dt,
                        })
                    except Exception as exc:  # noqa: BLE001
                        self.repair_events[i].append({
                            "step": int(self.total_steps[i]),
                            "stage": int(stage),
                            "error": err,
                            "threshold": tau,
                            "horizon": 0,
                            "error_msg": repr(exc),
                        })
                        self.trigger_streak[i] = 0
                    if self.repair_queue[i]:
                        actions[i] = self.repair_queue[i].pop(0)
                        self.steps[i, stage] += 1
                        self.repair_steps[i, stage] += 1
                        self.total_steps[i] += 1
                        continue

            actions[i] = self.plans[i, stage, self.ptr[i]]
            self.ptr[i] += 1
            self.steps[i, stage] += 1
            self.total_steps[i] += 1

        return actions


# ---------------------------------------------------------------------------
# Execution loop
# ---------------------------------------------------------------------------

def _save_frame(path: Path, frame: np.ndarray | None) -> str | None:
    if frame is None:
        return None
    from PIL import Image

    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = arr.astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return str(path)


def run_hierarchical(
    world,
    policy: HierarchicalPolicy,
    dataset,
    episodes: list[int],
    starts: list[int],
    goal_offset: int,
    eval_budget: int,
    callables: list[dict],
    output_dir: Path,
    record: bool = False,
) -> dict:
    """Run one episode per env, stop at policy finish or env termination."""
    from stable_worldmodel.world.world import _apply_callables, _extract_init_goal

    n = len(episodes)
    init_state, goal_state, _ = _extract_init_goal(
        dataset, episodes, starts, goal_offset
    )
    world.set_policy(policy)
    world.reset(seed=init_state.get("seed"))
    if callables:
        merged = {**init_state, **goal_state}
        for i in range(n):
            env_init = {k: v[i] for k, v in merged.items()}
            _apply_callables(world.envs.envs[i].unwrapped, callables, env_init)

    shape_prefix = world.infos["pixels"].shape[:2]
    for src in (init_state, goal_state):
        for k, v in src.items():
            if k in world.infos or k in goal_state:
                world.infos[k] = np.broadcast_to(
                    v[:, None, ...], shape_prefix + v.shape[1:]
                ).copy()
    goal_snapshot = {k: world.infos[k].copy() for k in goal_state}

    active = np.ones(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    done_step = np.full(n, eval_budget, dtype=np.int64)
    final_frame: list[np.ndarray | None] = [None] * n
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Start images come from the dataset initial state.
    start_frames = []
    for i in range(n):
        x = init_state["pixels"][i]
        start_frames.append(np.asarray(x).copy())
    recorded_frames = [[f] for f in start_frames] if record else None
    recorded_actions = [[] for _ in range(n)] if record else None
    recorded_stages = [[] for _ in range(n)] if record else None

    for t in range(eval_budget + 1):
        if not active.any():
            break
        actions = policy.get_action(world.infos)

        # Environments whose four segments are exhausted before the budget.
        newly_finished = active & policy.finished
        for i in np.flatnonzero(newly_finished):
            active[i] = False
            done_step[i] = t
            final_frame[i] = policy.last_frame[i]
        if not active.any() or t >= eval_budget:
            break

        was_active = active.copy()
        if record:
            for i in np.flatnonzero(was_active):
                recorded_actions[i].append(np.asarray(actions[i]).copy())
                recorded_stages[i].append(int(policy.stage[i]))
        _, _, terminateds, truncateds, infos = world.envs.step(
            actions, mask=active
        )
        world.infos = infos
        world.infos.update(copy.deepcopy(goal_snapshot))
        term = active & np.asarray(terminateds, dtype=bool)
        success |= term
        env_done = active & (
            np.asarray(terminateds, dtype=bool)
            | np.asarray(truncateds, dtype=bool)
        )
        px = infos["pixels"]
        if torch.is_tensor(px):
            px = px.detach().cpu().numpy()
        px = np.asarray(px)
        for i in np.flatnonzero(env_done):
            active[i] = False
            done_step[i] = t + 1
            final_frame[i] = px[i, 0] if px.ndim == 5 else px[i]
        if record:
            for i in np.flatnonzero(was_active):
                recorded_frames[i].append(
                    np.asarray(px[i, 0] if px.ndim == 5 else px[i]).copy()
                )
        policy.mark_done(env_done)

    episodes_out = []
    for i in range(n):
        rec = {
            "index": i,
            "episode": int(episodes[i]),
            "start": int(starts[i]),
            "success": bool(success[i]),
            "steps": int(done_step[i]),
            "stage_steps": policy.steps[i].tolist(),
            "total_action_steps": int(policy.total_steps[i]),
            "subgoal_reached": policy.reached[i].tolist(),
            "subgoal_miss": policy.miss[i].tolist(),
            "reach_steps": policy.reach_step[i].tolist(),
            "reach_distance": [
                None if not np.isfinite(x) else float(x)
                for x in policy.reach_distance[i]
            ],
            "stage_start_steps": policy.stage_start[i].tolist(),
            "stage_end_steps": policy.stage_end[i].tolist(),
            "stage_end_distance": [
                None if not np.isfinite(x) else float(x)
                for x in policy.end_distance[i]
            ],
            "distances": policy.distances[i],
            "monitor_triggers": policy.trigger_count[i].tolist(),
            "repair_count": policy.repair_count[i].tolist(),
            "repair_steps": policy.repair_steps[i].tolist(),
            "trigger_events": policy.repair_events[i],
            "monitor_errors": policy.monitor_errors[i],
            "frames": {},
        }

        start_path = _save_frame(
            frames_dir / f"task{i:03d}_start.png", start_frames[i]
        )
        rec["frames"]["start"] = start_path
        for k in range(3):
            if policy.reach_frame[i][k] is not None:
                rec["frames"][f"g{k+1}_reached"] = _save_frame(
                    frames_dir / f"task{i:03d}_g{k+1}_reached.png",
                    policy.reach_frame[i][k],
                )
            if policy.miss[i, k] and policy.end_frame[i][k] is not None:
                rec["frames"][f"g{k+1}_miss"] = _save_frame(
                    frames_dir / f"task{i:03d}_g{k+1}_miss.png",
                    policy.end_frame[i][k],
                )
        f = final_frame[i]
        if f is None:
            f = policy.last_frame[i]
        rec["frames"]["final"] = _save_frame(
            frames_dir / f"task{i:03d}_final_{'success' if success[i] else 'fail'}.png",
            f,
        )
        episodes_out.append(rec)

    return {
        "success": success,
        "episodes": episodes_out,
        "start_frames": start_frames,
        "final_frames": final_frame,
        "recorded_frames": recorded_frames,
        "recorded_actions": recorded_actions,
        "recorded_stages": recorded_stages,
    }
