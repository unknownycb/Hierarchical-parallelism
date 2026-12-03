"""Differentiable LEAP planner for frozen LeWM models."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from stable_worldmodel import PlanConfig

from leap.models import leap_energy


class LEAPSolver:
    """L-BFGS action-horizon optimizer with latent + descriptor energy."""

    def __init__(
        self,
        model: Any,
        proposal: torch.nn.Module,
        decoder: torch.nn.Module,
        descriptor_mean: np.ndarray,
        descriptor_std: np.ndarray,
        descriptor_key: str,
        candidates: int,
        context_key: str | None = None,
        context_mean: np.ndarray | None = None,
        context_std: np.ndarray | None = None,
        action_mean: np.ndarray | None = None,
        action_std: np.ndarray | None = None,
        device: str | torch.device = "cuda",
        batch_size: int = 8,
        lambda_s: float = 10.0,
        terminal_window: int = 2,
        noise_scale: float = 0.1,
        max_iter: int = 10,
        history_size: int = 100,
        lr: float = 1.0,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        seed: int = 42,
    ):
        self.model = model
        self.proposal = proposal.to(device).eval()
        self.decoder = decoder.to(device).eval()
        self.proposal.requires_grad_(False)
        self.decoder.requires_grad_(False)
        self.device = torch.device(device)
        self.descriptor_mean = torch.as_tensor(
            descriptor_mean, dtype=torch.float32, device=self.device
        )
        self.descriptor_std = torch.as_tensor(
            descriptor_std, dtype=torch.float32, device=self.device
        )
        self.descriptor_key = descriptor_key
        self.context_key = context_key
        self.context_mean = (
            torch.as_tensor(context_mean, dtype=torch.float32, device=self.device)
            if context_mean is not None else None
        )
        self.context_std = (
            torch.as_tensor(context_std, dtype=torch.float32, device=self.device)
            if context_std is not None else None
        )
        self.action_mean = (
            torch.as_tensor(action_mean, dtype=torch.float32, device=self.device)
            if action_mean is not None else None
        )
        self.action_std = (
            torch.as_tensor(action_std, dtype=torch.float32, device=self.device)
            if action_std is not None else None
        )
        self.candidates = int(candidates)
        self.batch_size = int(batch_size)
        self.lambda_s = float(lambda_s)
        self.terminal_window = int(terminal_window)
        self.noise_scale = float(noise_scale)
        self.max_iter = int(max_iter)
        self.history_size = int(history_size)
        self.lr = float(lr)
        self.tolerance_grad = float(tolerance_grad)
        self.tolerance_change = float(tolerance_change)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(seed)

        self._configured = False
        self._n_envs = None
        self._raw_action_dim = None
        self._action_dim = None
        self._horizon = None
        self._action_block = None
        self.action_low = None
        self.action_high = None
        self.solve_times: list[float] = []
        self.last_costs: torch.Tensor | None = None
        self.last_solver_error: str | None = None

    def configure(self, *, action_space, n_envs: int, config: PlanConfig) -> None:
        self._n_envs = int(n_envs)
        self._action_space = action_space
        self._raw_action_dim = int(np.prod(action_space.shape[1:]))
        self._action_block = int(config.action_block)
        self._horizon = int(config.horizon)
        self._action_dim = self._raw_action_dim * self._action_block
        low = np.asarray(action_space.low)[0]
        high = np.asarray(action_space.high)[0]
        low = np.tile(np.asarray(low, dtype=np.float32), self._action_block)
        high = np.tile(np.asarray(high, dtype=np.float32), self._action_block)
        if self.action_mean is not None and self.action_std is not None:
            mean = self.action_mean.detach().cpu().numpy()
            std = self.action_std.detach().cpu().numpy()
            if mean.shape[0] != self._raw_action_dim:
                raise ValueError("action_mean dimension does not match action space")
            low = (low - np.tile(mean, self._action_block)) / np.tile(
                std, self._action_block
            )
            high = (high - np.tile(mean, self._action_block)) / np.tile(
                std, self._action_block
            )
        self.action_low = torch.as_tensor(low, device=self.device).view(1, 1, -1)
        self.action_high = torch.as_tensor(high, device=self.device).view(1, 1, -1)
        self._configured = True

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def dtype(self) -> torch.dtype:
        try:
            return next(self.model.parameters()).dtype
        except (AttributeError, StopIteration):
            return torch.float32

    def __call__(self, *args, **kwargs) -> dict:
        return self.solve(*args, **kwargs)

    def _move_info(self, info_dict: dict) -> dict:
        out = {}
        for key, value in info_dict.items():
            if torch.is_tensor(value):
                out[key] = value.to(self.device)
            elif isinstance(value, np.ndarray):
                out[key] = torch.as_tensor(value, device=self.device)
            else:
                out[key] = value
        return out

    def _slice_info(self, info_dict: dict, start: int, end: int) -> dict:
        out = {}
        for key, value in info_dict.items():
            if torch.is_tensor(value):
                out[key] = value[start:end]
            elif isinstance(value, np.ndarray):
                out[key] = value[start:end]
            elif isinstance(value, list):
                out[key] = value[start:end]
            else:
                out[key] = value
        return out

    def _encode(self, info_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            current = self.model.encode({"pixels": info_dict["pixels"]})["emb"]
            goal = self.model.encode({"pixels": info_dict["goal"]})["emb"]
            if current.ndim == 3:
                current = current[:, -1]
            if goal.ndim == 3:
                goal = goal[:, -1]
        return current, goal

    def _goal_descriptor(self, info_dict: dict) -> torch.Tensor:
        key = f"goal_{self.descriptor_key}"
        if key not in info_dict:
            raise KeyError(
                f"missing {key}; available goal keys: "
                f"{[k for k in info_dict if k.startswith('goal')]}"
            )
        value = info_dict[key]
        if value.ndim == 3:
            value = value[:, -1]
        value = value.to(self.device).float()
        if value.shape[-1] != self.descriptor_mean.numel():
            raise ValueError(
                f"{key} has dim {value.shape[-1]}, expected "
                f"{self.descriptor_mean.numel()}"
            )
        return (value - self.descriptor_mean) / self.descriptor_std

    def _proposal_context(
        self, info_dict: dict
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.context_key:
            return None, None
        current_key = self.context_key
        goal_key = f"goal_{self.context_key}"
        if current_key not in info_dict or goal_key not in info_dict:
            raise KeyError(
                f"missing proposal context {current_key}/{goal_key}; "
                f"available keys={sorted(info_dict.keys())}"
            )
        current = info_dict[current_key]
        goal = info_dict[goal_key]
        if current.ndim == 3:
            current = current[:, -1]
        if goal.ndim == 3:
            goal = goal[:, -1]
        current = current.to(self.device).float()
        goal = goal.to(self.device).float()
        return (
            (current - self.context_mean) / self.context_std,
            (goal - self.context_mean) / self.context_std,
        )

    def _rollout(
        self, info_dict: dict, actions: torch.Tensor, z_t: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Differentiable rollout of `actions` through the frozen LeWM predictor.

        The installed stable-worldmodel `rollout` expects a different image
        layout than the evaluator supplies, so use the native predictor API
        directly when available. The fake model used in unit tests exposes only
        the compact `rollout` API and keeps the fallback path testable.
        """
        if (
            z_t is not None
            and hasattr(self.model, "action_encoder")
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
        rollout_info = {"pixels": info_dict["pixels"]}
        return self.model.rollout(rollout_info, actions)["predicted_emb"]

    def _energy(
        self,
        predicted: torch.Tensor,
        goal_latent: torch.Tensor,
        goal_descriptor: torch.Tensor,
    ) -> torch.Tensor:
        decoded = self.decoder(predicted)
        return leap_energy(
            predicted,
            goal_latent,
            decoded,
            goal_descriptor,
            lambda_s=self.lambda_s,
            window=self.terminal_window,
        )

    def _initial_candidates(
        self,
        z_t: torch.Tensor,
        z_g: torch.Tensor,
        context_t: torch.Tensor | None = None,
        context_g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            center = self.proposal(z_t, z_g, context_t, context_g)
        if self.candidates == 1:
            return center.unsqueeze(1)
        noise = torch.randn(
            center.shape[0],
            self.candidates - 1,
            center.shape[1],
            center.shape[2],
            generator=self.torch_gen,
            device=self.device,
            dtype=center.dtype,
        )
        return torch.cat(
            [center.unsqueeze(1), center.unsqueeze(1) + self.noise_scale * noise],
            dim=1,
        )

    def _solve_batch(self, info_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
        z_t, z_g = self._encode(info_dict)
        goal_desc = self._goal_descriptor(info_dict)
        context_t, context_g = self._proposal_context(info_dict)
        candidates = self._initial_candidates(
            z_t, z_g, context_t, context_g
        ).detach()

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
                pred = self._rollout(info_dict, variable.unsqueeze(1), z_t=z_t)
                energy = self._energy(pred, z_g, goal_desc)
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
                pred = self._rollout(
                    info_dict, candidates[:, k].unsqueeze(1), z_t=z_t
                )
                energies.append(self._energy(pred, z_g, goal_desc))
            costs = torch.cat(energies, dim=1)  # (B, K)
            safe = torch.where(
                torch.isfinite(costs), costs, torch.full_like(costs, float("inf"))
            )
            finite_any = torch.isfinite(costs).any(dim=1)
            best_k = safe.argmin(dim=1)
            row = torch.arange(costs.shape[0], device=self.device)
            best = candidates[row, best_k]
            # Fall back to a finite proposal center, or normalized zero action,
            # if every candidate energy is bad.
            with torch.no_grad():
                raw_center = self.proposal(z_t, z_g, context_t, context_g)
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

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        if not self._configured:
            raise RuntimeError("LEAPSolver.configure() must be called first")
        started = time.perf_counter()
        info_dict = self._move_info(info_dict)
        total_envs = len(next(iter(info_dict.values())))
        batch_size = max(1, self.batch_size)
        actions = []
        costs = []
        for start in range(0, total_envs, batch_size):
            end = min(start + batch_size, total_envs)
            batch_info = self._slice_info(info_dict, start, end)
            batch_actions, batch_costs = self._solve_batch(batch_info)
            actions.append(batch_actions.cpu())
            costs.append(batch_costs.cpu())
        self.solve_times.append(time.perf_counter() - started)
        result_actions = torch.cat(actions, dim=0)
        self.last_costs = torch.cat(costs, dim=0)
        return {
            "actions": result_actions,
            "cost": self.last_costs,
            "solve_times": list(self.solve_times),
        }
