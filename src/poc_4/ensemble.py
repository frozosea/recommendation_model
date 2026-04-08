from __future__ import annotations

import numpy as np


def standardize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mu = float(x.mean()) if x.size else 0.0
    sig = float(x.std()) if x.size else 1.0
    if sig < 1e-6:
        sig = 1.0
    return (x - mu) / sig


def rank01(x: np.ndarray) -> np.ndarray:
    """Return per-list rank score in [0,1], higher=better."""

    x = x.astype(np.float32)
    if x.size == 0:
        return x
    if x.size == 1:
        return np.array([1.0], dtype=np.float32)
    order = np.argsort(-x)
    ranks = np.empty_like(order, dtype=np.int32)
    ranks[order] = np.arange(int(x.size), dtype=np.int32)
    return (1.0 - (ranks.astype(np.float32) / float(x.size - 1))).astype(np.float32)


def sigmoid01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = np.clip(x, -50.0, 50.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def log_pop_prior(item_ids: list[int], pop_counts: np.ndarray) -> np.ndarray:
    if not item_ids:
        return np.zeros((0,), dtype=np.float32)
    idx = np.asarray(item_ids, dtype=np.int32)
    vals = pop_counts[idx].astype(np.float32)
    return np.log1p(vals)


def ensemble_scores(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    w_a: float,
    w_b: float,
    pop: np.ndarray | None = None,
    pop_alpha: float = 0.0,
    standardize_each: bool = True,
    method: str = "zscore",  # zscore|raw|sigmoid|rank
    temp_a: float = 1.0,
    temp_b: float = 1.0,
) -> np.ndarray:
    method = str(method)

    def _prep(scores: np.ndarray, *, temp: float) -> np.ndarray:
        x = scores.astype(np.float32)
        t = float(temp)
        if t <= 0:
            t = 1.0
        x = x / t
        if method == "zscore":
            return standardize(x)
        if method == "raw":
            return standardize(x) if standardize_each else x
        if method == "sigmoid":
            y = sigmoid01(x)
            return standardize(y) if standardize_each else y
        if method == "rank":
            y = rank01(x)
            return standardize(y) if standardize_each else y
        raise ValueError(f"Unknown ensemble method: {method}")

    a = _prep(scores_a, temp=float(temp_a))
    b = _prep(scores_b, temp=float(temp_b))
    out = float(w_a) * a + float(w_b) * b
    if pop is not None and float(pop_alpha) != 0.0:
        p = standardize(pop) if bool(standardize_each) else pop.astype(np.float32)
        out = out + float(pop_alpha) * p
    return out.astype(np.float32)
