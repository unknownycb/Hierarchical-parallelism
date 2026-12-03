"""Small differentiable networks and the LEAP energy."""

from __future__ import annotations

import torch
from torch import nn


class ActionProposal(nn.Module):
    """Goal-conditioned five-block action proposal."""

    def __init__(
        self,
        input_dim: int,
        hidden: int,
        action_dim: int,
        action_block: int,
        horizon: int,
        context_dim: int = 0,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.action_block = int(action_block)
        self.horizon = int(horizon)
        self.context_dim = int(context_dim)
        output_dim = self.action_dim * self.action_block * self.horizon
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(
        self,
        z_t: torch.Tensor,
        z_g: torch.Tensor,
        context_t: torch.Tensor | None = None,
        context_g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pieces = [z_t, z_g]
        if self.context_dim > 0:
            if context_t is None or context_g is None:
                raise ValueError("context_t/context_g required when context_dim > 0")
            pieces.extend([context_t, context_g])
        x = torch.cat(pieces, dim=-1)
        # LeWM's action encoder consumes z-scored actions; the proposal must
        # therefore be able to emit values outside [-1, 1] (especially Cube).
        out = self.net(x)
        return out.reshape(
            z_t.shape[0], self.horizon, self.action_dim * self.action_block
        )


class DescriptorDecoder(nn.Module):
    """Frozen-latent decoder used by the terminal-state energy."""

    def __init__(self, input_dim: int, hidden: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def leap_energy(
    predicted_emb: torch.Tensor,
    goal_emb: torch.Tensor,
    decoded_descriptors: torch.Tensor,
    goal_descriptor: torch.Tensor,
    lambda_s: float = 10.0,
    window: int = 2,
) -> torch.Tensor:
    """Compute `C_latent + lambda_s * E_terminal`.

    Shapes:
        predicted_emb: (B, S, T, D)
        goal_emb: (B, D)
        decoded_descriptors: (B, S, T, Dd)
        goal_descriptor: (B, Dd)

    Returns:
        (B, S) energy.
    """
    if predicted_emb.ndim != 4 or decoded_descriptors.ndim != 4:
        raise ValueError("predicted_emb and decoded_descriptors must be 4-D")
    if predicted_emb.shape[2] < window:
        raise ValueError("rollout is shorter than the terminal window")
    if decoded_descriptors.shape[2] != predicted_emb.shape[2]:
        raise ValueError("decoded descriptor horizon does not match rollout")

    latent = ((predicted_emb[:, :, -1, :] - goal_emb[:, None, :]) ** 2).sum(-1)
    tail = decoded_descriptors[:, :, -window:, :]
    terminal = ((tail - goal_descriptor[:, None, None, :]) ** 2).mean(
        dim=(-1, -2)
    )
    return latent + float(lambda_s) * terminal
