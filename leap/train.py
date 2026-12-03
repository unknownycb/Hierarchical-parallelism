"""Training utilities for the LEAP proposal and descriptor decoder."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from leap.models import ActionProposal, DescriptorDecoder


def _as_tensor(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def _loader(
    z_t: np.ndarray,
    z_g: np.ndarray,
    actions: np.ndarray,
    batch_size: int,
    shuffle: bool,
    context_t: np.ndarray | None = None,
    context_g: np.ndarray | None = None,
) -> DataLoader:
    tensors = [_as_tensor(z_t), _as_tensor(z_g)]
    if context_t is not None or context_g is not None:
        if context_t is None or context_g is None:
            raise ValueError("both context arrays are required")
        tensors.extend([_as_tensor(context_t), _as_tensor(context_g)])
    tensors.append(_as_tensor(actions))
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )


def train_proposal(
    train: dict,
    val: dict,
    action_dim: int,
    action_block: int,
    horizon: int,
    latent_dim: int | None = None,
    context_dim: int = 0,
    hidden: int = 512,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str | torch.device = "cuda",
    patience: int = 10,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[ActionProposal, dict]:
    torch.manual_seed(seed)
    if latent_dim is None:
        latent_dim = int(train["z_t"].shape[1])
    model = ActionProposal(
        input_dim=2 * latent_dim + 2 * context_dim,
        hidden=hidden,
        action_dim=action_dim,
        action_block=action_block,
        horizon=horizon,
        context_dim=context_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    train_context = (
        train.get("context_t"), train.get("context_g")
    ) if context_dim > 0 else (None, None)
    val_context = (
        val.get("context_t"), val.get("context_g")
    ) if context_dim > 0 else (None, None)
    train_loader = _loader(
        train["z_t"], train["z_g"], train["actions"], batch_size, True,
        *train_context,
    )
    val_loader = None
    if val is not None and len(val.get("z_t", [])) > 0:
        val_loader = _loader(
            val["z_t"], val["z_g"], val["actions"], batch_size, False,
            *val_context,
        )

    history = {"train_loss": [], "val_loss": [], "best_epoch": -1}
    best_loss = float("inf")
    best_state = None
    stale = 0
    for epoch in range(epochs):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            if context_dim > 0:
                z_t, z_g, ctx_t, ctx_g, target = batch
                ctx_t = ctx_t.to(device, non_blocking=True)
                ctx_g = ctx_g.to(device, non_blocking=True)
            else:
                z_t, z_g, target = batch
                ctx_t = ctx_g = None
            z_t = z_t.to(device, non_blocking=True)
            z_g = z_g.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(z_t, z_g, ctx_t, ctx_g)
            loss = nn.functional.mse_loss(pred, target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(z_t)
            count += len(z_t)
        train_loss = total / max(count, 1)

        val_loss = float("nan")
        if val_loader is not None:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    if context_dim > 0:
                        z_t, z_g, ctx_t, ctx_g, target = batch
                        ctx_t = ctx_t.to(device, non_blocking=True)
                        ctx_g = ctx_g.to(device, non_blocking=True)
                    else:
                        z_t, z_g, target = batch
                        ctx_t = ctx_g = None
                    z_t = z_t.to(device, non_blocking=True)
                    z_g = z_g.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                    loss = nn.functional.mse_loss(
                        model(z_t, z_g, ctx_t, ctx_g), target
                    )
                    total += float(loss) * len(z_t)
                    count += len(z_t)
            val_loss = total / max(count, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if verbose:
            print(
                f"proposal epoch {epoch + 1:02d}/{epochs}: "
                f"train={train_loss:.6f} val={val_loss:.6f} "
                f"({time.time() - started:.1f}s)"
            )

        monitored = val_loss if np.isfinite(val_loss) else train_loss
        if monitored < best_loss - 1e-6:
            best_loss = monitored
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"proposal early stop at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best_loss
    return model, history


def train_decoder(
    train: dict,
    val: dict,
    descriptor_dim: int,
    latent_dim: int | None = None,
    hidden: int = 256,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str | torch.device = "cuda",
    patience: int = 10,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[DescriptorDecoder, dict]:
    torch.manual_seed(seed)
    if latent_dim is None:
        latent_dim = int(train["z"].shape[1])
    model = DescriptorDecoder(latent_dim, hidden, descriptor_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    train_loader = DataLoader(
        TensorDataset(
            _as_tensor(train["z"]), _as_tensor(train["descriptor"])
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = None
    if val is not None and len(val.get("z", [])) > 0:
        val_loader = DataLoader(
            TensorDataset(
                _as_tensor(val["z"]), _as_tensor(val["descriptor"])
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

    history = {"train_loss": [], "val_loss": [], "best_epoch": -1}
    best_loss = float("inf")
    best_state = None
    stale = 0
    for epoch in range(epochs):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        for z, target in train_loader:
            z = z.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(z), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(z)
            count += len(z)
        train_loss = total / max(count, 1)

        val_loss = float("nan")
        if val_loader is not None:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for z, target in val_loader:
                    z = z.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                    loss = nn.functional.mse_loss(model(z), target)
                    total += float(loss) * len(z)
                    count += len(z)
            val_loss = total / max(count, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if verbose:
            print(
                f"decoder epoch {epoch + 1:02d}/{epochs}: "
                f"train={train_loss:.6f} val={val_loss:.6f} "
                f"({time.time() - started:.1f}s)"
            )

        monitored = val_loss if np.isfinite(val_loss) else train_loss
        if monitored < best_loss - 1e-6:
            best_loss = monitored
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"decoder early stop at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best_loss
    return model, history


def save_proposal(
    path: str | Path,
    model: ActionProposal,
    latent_dim: int,
    hidden: int,
    action_dim: int,
    action_block: int,
    horizon: int,
    context_dim: int = 0,
    context_mean: np.ndarray | None = None,
    context_std: np.ndarray | None = None,
    **extra,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "latent_dim": int(latent_dim),
        "input_dim": int(2 * latent_dim + 2 * context_dim),
        "hidden": int(hidden),
        "action_dim": int(action_dim),
        "action_block": int(action_block),
        "horizon": int(horizon),
        "context_dim": int(context_dim),
        **extra,
    }
    if context_mean is not None:
        payload["context_mean"] = np.asarray(context_mean, dtype=np.float32)
    if context_std is not None:
        payload["context_std"] = np.asarray(context_std, dtype=np.float32)
    torch.save(payload, path)


def proposal_metadata(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_proposal(path: str | Path, device="cpu") -> ActionProposal:
    payload = proposal_metadata(path)
    model = ActionProposal(
        input_dim=payload["input_dim"],
        hidden=payload["hidden"],
        action_dim=payload["action_dim"],
        action_block=payload["action_block"],
        horizon=payload["horizon"],
        context_dim=payload.get("context_dim", 0),
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def save_decoder(
    path: str | Path,
    model: DescriptorDecoder,
    latent_dim: int,
    hidden: int,
    descriptor_dim: int,
    descriptor_key: str,
    mean: np.ndarray,
    std: np.ndarray,
    **extra,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "latent_dim": int(latent_dim),
            "hidden": int(hidden),
            "descriptor_dim": int(descriptor_dim),
            "descriptor_key": str(descriptor_key),
            "mean": np.asarray(mean, dtype=np.float32),
            "std": np.asarray(std, dtype=np.float32),
            **extra,
        },
        path,
    )


def load_decoder(path: str | Path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = DescriptorDecoder(
        payload["latent_dim"], payload["hidden"], payload["descriptor_dim"]
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload["mean"], payload["std"]
