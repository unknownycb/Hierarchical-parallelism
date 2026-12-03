"""Shared evaluation utilities for LEAP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt


def sample_eval_rows(
    ep_idx: np.ndarray,
    step_idx: np.ndarray,
    ep_len: np.ndarray,
    num_eval: int,
    goal_offset: int = 25,
    seed: int = 42,
) -> np.ndarray:
    """Sample sorted, unique dataset rows whose goal is inside the episode."""
    ep_idx = np.asarray(ep_idx, dtype=np.int64)
    step_idx = np.asarray(step_idx, dtype=np.int64)
    ep_len = np.asarray(ep_len, dtype=np.int64)
    valid = step_idx + goal_offset < ep_len[ep_idx]
    rows = np.flatnonzero(valid)
    if len(rows) < num_eval:
        raise ValueError(
            f"only {len(rows)} valid eval starts, requested {num_eval}"
        )
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(rows), size=num_eval, replace=False)
    return np.sort(rows[picked])


def build_img_transform(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def build_process(dataset, keys: list[str]) -> dict:
    process = {}
    for col in keys:
        if col == "pixels":
            continue
        values = dataset.get_col_data(col)
        values = values[~np.isnan(values).any(axis=1)]
        scaler = preprocessing.StandardScaler().fit(values)
        process[col] = scaler
        if col != "action":
            process[f"goal_{col}"] = scaler
    return process


def _load_from_config_weights(cfg_path: str, wts_path: str, device) -> torch.nn.Module:
    import json as _json
    from hydra.utils import instantiate

    with open(cfg_path) as handle:
        cfg = _json.load(handle)
    model = instantiate(cfg)
    state = torch.load(wts_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


def load_lewm(checkpoint_path: str, device="cpu") -> torch.nn.Module:
    path = Path(checkpoint_path)
    if path.is_file() and path.suffix == ".ckpt":
        model = torch.load(str(path), map_location=device, weights_only=False)
        return model.eval()
    if path.is_dir():
        config = path / "config.json"
        weights = path / "weights.pt"
        if config.exists() and weights.exists():
            return _load_from_config_weights(str(config), str(weights), device)
        objects = sorted(path.glob("*_object.ckpt"))
        if objects:
            model = torch.load(str(objects[-1]), map_location=device, weights_only=False)
            return model.eval()
    raise FileNotFoundError(f"cannot load LeWM checkpoint from {checkpoint_path}")


def save_result(path: str | Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=_json_default))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")
