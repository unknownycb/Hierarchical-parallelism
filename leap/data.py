"""Dataset construction for LEAP action proposals and descriptor decoders."""

from __future__ import annotations

import h5py
import hdf5plugin  # noqa: F401 - required for Blosc-compressed Cube HDF5
import numpy as np

from leap.config import DatasetSpec, get_spec


__all__ = [
    "DatasetSpec",
    "get_spec",
    "episode_metadata",
    "build_valid_mask",
    "split_episodes",
    "make_proposal_samples",
    "build_proposal_dataset",
    "build_decoder_dataset",
    "load_descriptor",
]


def episode_metadata(h5_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as handle:
        return (
            handle["ep_idx"][:].astype(np.int64),
            handle["step_idx"][:].astype(np.int64),
            handle["ep_len"][:].astype(np.int64),
            handle["action"][:].astype(np.float32),
        )


def build_valid_mask(
    ep_idx: np.ndarray,
    step_idx: np.ndarray,
    ep_len: np.ndarray,
    actions: np.ndarray,
    goal_offset: int = 25,
    plan_len: int = 25,
) -> np.ndarray:
    """Mark rows with a same-episode goal and a finite action target window."""
    ep_idx = np.asarray(ep_idx, dtype=np.int64)
    step_idx = np.asarray(step_idx, dtype=np.int64)
    ep_len = np.asarray(ep_len, dtype=np.int64)
    actions = np.asarray(actions)
    n = len(ep_idx)
    if len(step_idx) != n or len(actions) != n:
        raise ValueError("metadata arrays must have the same length")

    rows = np.arange(n)
    valid = step_idx + goal_offset < ep_len[ep_idx]
    goal_ok = rows + goal_offset < n
    valid &= goal_ok
    if goal_ok.any():
        valid[goal_ok] &= ep_idx[rows[goal_ok] + goal_offset] == ep_idx[rows[goal_ok]]

    # Target window must remain inside one episode.
    last = rows + plan_len - 1
    window_ok = last < n
    valid &= window_ok
    if window_ok.any():
        valid[window_ok] &= ep_idx[last[window_ok]] == ep_idx[rows[window_ok]]

    # Target window must contain no non-finite actions.
    finite = np.isfinite(actions).all(axis=1)
    prefix = np.concatenate([[0], np.cumsum(finite.astype(np.int32))])
    window_ok = rows + plan_len <= n
    complete = np.zeros(n, dtype=bool)
    if window_ok.any():
        starts = rows[window_ok]
        complete[window_ok] = (prefix[starts + plan_len] - prefix[starts]) == plan_len
    valid &= complete
    return valid.astype(bool)


def split_episodes(
    ep_idx: np.ndarray,
    valid: np.ndarray,
    val_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split valid rows by episode into train/validation row indices."""
    ep_idx = np.asarray(ep_idx, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    rows = np.flatnonzero(valid)
    if rows.size == 0:
        return rows, rows
    episodes = np.unique(ep_idx[rows])
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n_val = max(1, int(round(len(episodes) * val_fraction)))
    n_val = min(n_val, len(episodes))
    val_eps = episodes[:n_val]
    val_set = set(val_eps.tolist())
    is_val = np.array([int(e) in val_set for e in ep_idx[rows]], dtype=bool)
    return rows[~is_val], rows[is_val]


def make_proposal_samples(
    embeddings: np.ndarray,
    actions: np.ndarray,
    ep_idx: np.ndarray,
    step_idx: np.ndarray,
    ep_len: np.ndarray,
    rows: np.ndarray,
    goal_offset: int = 25,
    plan_len: int = 25,
    horizon: int = 5,
    action_block: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(z_t, z_goal, target-action-blocks)` arrays for proposal training."""
    if plan_len != horizon * action_block:
        raise ValueError("plan_len must equal horizon * action_block")
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raw_dim = actions.shape[1]
        return (
            np.empty((0, embeddings.shape[1]), dtype=np.float32),
            np.empty((0, embeddings.shape[1]), dtype=np.float32),
            np.empty((0, horizon, action_block * raw_dim), dtype=np.float32),
        )

    valid = build_valid_mask(
        ep_idx, step_idx, ep_len, actions,
        goal_offset=goal_offset, plan_len=plan_len,
    )
    if not valid[rows].all():
        bad = rows[~valid[rows]]
        raise ValueError(f"{len(bad)} proposal rows are invalid; first={bad[:5].tolist()}")

    z_t = np.asarray(embeddings[rows], dtype=np.float32)
    z_g = np.asarray(embeddings[rows + goal_offset], dtype=np.float32)
    if not np.isfinite(z_t).all() or not np.isfinite(z_g).all():
        raise ValueError("non-finite LeWM embedding in proposal samples")

    action_idx = rows[:, None] + np.arange(plan_len, dtype=np.int64)
    raw = np.asarray(actions[action_idx], dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite action in proposal target")
    targets = raw.reshape(len(rows), horizon, action_block * actions.shape[1])
    return z_t, z_g, targets


def _sample_rows(rows: np.ndarray, limit: int | None, rng: np.random.Generator) -> np.ndarray:
    if limit is None or len(rows) <= limit:
        return rows
    picked = rng.choice(len(rows), size=limit, replace=False)
    return np.sort(rows[picked])


def build_proposal_dataset(
    spec: DatasetSpec,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict:
    """Load metadata + frozen embeddings and build train/val proposal tensors."""
    ep_idx, step_idx, ep_len, actions = episode_metadata(spec.h5_path)
    emb_file = np.load(spec.embeddings_path, mmap_mode="r")
    embeddings = emb_file["embeddings"]
    if embeddings.shape[0] != len(actions):
        raise ValueError("embedding rows do not match HDF5 rows")

    valid = build_valid_mask(
        ep_idx, step_idx, ep_len, actions,
        goal_offset=spec.goal_offset, plan_len=spec.plan_len,
    )
    if valid.any():
        finite_emb = np.isfinite(embeddings[np.flatnonzero(valid)]).all(axis=1)
        tmp = np.zeros_like(valid)
        tmp[np.flatnonzero(valid)] = finite_emb
        valid &= tmp

    train_rows, val_rows = split_episodes(ep_idx, valid, val_fraction=0.05, seed=seed)
    rng = np.random.default_rng(seed)
    train_limit = max_samples
    val_limit = None
    if max_samples is not None:
        # Keep the 95/5 episode ratio when capping the proposal pool.
        val_limit = max(1, int(round(max_samples * 0.05 / 0.95)))
    train_rows = _sample_rows(train_rows, train_limit, rng)
    val_rows = _sample_rows(val_rows, val_limit, rng)

    raw_context = {}
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        raw_context[split] = (
            load_proposal_context(spec, rows),
            load_proposal_context(spec, rows + spec.goal_offset),
        )

    train_context = np.concatenate(
        [raw_context["train"][0], raw_context["train"][1]], axis=0
    )
    context_mean = train_context.mean(axis=0).astype(np.float32)
    context_std = train_context.std(axis=0).astype(np.float32)
    context_std[context_std < 1e-6] = 1.0

    finite_actions = actions[np.isfinite(actions).all(axis=1)]
    action_mean = finite_actions.mean(axis=0).astype(np.float32)
    action_std = finite_actions.std(axis=0).astype(np.float32)
    action_std[action_std < 1e-6] = 1.0

    target_mean = np.tile(action_mean, spec.action_block)
    target_std = np.tile(action_std, spec.action_block)
    out = {
        "context_mean": context_mean,
        "context_std": context_std,
        "action_mean": action_mean,
        "action_std": action_std,
    }
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        z_t, z_g, targets = make_proposal_samples(
            embeddings, actions, ep_idx, step_idx, ep_len, rows,
            goal_offset=spec.goal_offset, plan_len=spec.plan_len,
            horizon=spec.horizon, action_block=spec.action_block,
        )
        ctx_t, ctx_g = raw_context[split]
        out[split] = {
            "z_t": z_t,
            "z_g": z_g,
            "context_t": ((ctx_t - context_mean) / context_std).astype(np.float32),
            "context_g": ((ctx_g - context_mean) / context_std).astype(np.float32),
            "actions": ((targets - target_mean) / target_std).astype(np.float32),
            "episode_ids": ep_idx[rows],
        }
    return out


def load_column(spec: DatasetSpec, key: str, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if key == "proprio":
        data = np.load(spec.embeddings_path, mmap_mode="r")["proprio"]
        return np.asarray(data[rows], dtype=np.float32)
    with h5py.File(spec.h5_path, "r") as handle:
        if key not in handle:
            raise KeyError(f"{key} not in {spec.h5_path}")
        return np.asarray(handle[key][rows], dtype=np.float32)


def load_descriptor(spec: DatasetSpec, rows: np.ndarray) -> np.ndarray:
    return load_column(spec, spec.descriptor_key, rows)


def load_proposal_context(spec: DatasetSpec, rows: np.ndarray) -> np.ndarray:
    if not spec.context_key:
        raise ValueError("dataset has no proposal context key")
    return load_column(spec, spec.context_key, rows)


def build_decoder_dataset(
    spec: DatasetSpec,
    n_train: int = 9000,
    n_val: int = 1000,
    seed: int = 42,
) -> dict:
    """Build a small latent-to-descriptor dataset with train-only normalization."""
    ep_idx, _, _, _ = episode_metadata(spec.h5_path)
    emb = np.load(spec.embeddings_path, mmap_mode="r")["embeddings"]
    n = min(len(emb), len(ep_idx))
    rng = np.random.default_rng(seed)
    need = n_train + n_val
    if n < need:
        raise ValueError(f"{spec.name} has only {n} rows, need {need}")
    rows = np.sort(rng.choice(n, size=need, replace=False))

    z = np.asarray(emb[rows], dtype=np.float32)
    y = load_descriptor(spec, rows)
    finite = np.isfinite(z).all(axis=1) & np.isfinite(y).all(axis=1)
    rows, z, y = rows[finite], z[finite], y[finite]
    if len(rows) < need:
        # Refill deterministically if the random draw contained bad rows.
        extra = np.setdiff1d(np.arange(n), rows, assume_unique=False)
        rng.shuffle(extra)
        need_more = need - len(rows)
        extra = np.sort(extra[:need_more])
        z = np.concatenate([z, np.asarray(emb[extra], dtype=np.float32)], axis=0)
        y = np.concatenate([y, load_descriptor(spec, extra)], axis=0)
        rows = np.concatenate([rows, extra], axis=0)
    if len(rows) < need:
        raise ValueError(f"could not find {need} finite decoder rows")

    train = slice(0, n_train)
    val = slice(n_train, need)
    mean = y[train].mean(axis=0).astype(np.float32)
    std = y[train].std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return {
        "train": {
            "z": z[train],
            "descriptor": ((y[train] - mean) / std).astype(np.float32),
        },
        "val": {
            "z": z[val],
            "descriptor": ((y[val] - mean) / std).astype(np.float32),
        },
        "mean": mean,
        "std": std,
        "rows": rows,
        "descriptor_key": spec.descriptor_key,
    }
