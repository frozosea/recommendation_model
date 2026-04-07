from __future__ import annotations

import numpy as np


def standardize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mu = float(x.mean()) if x.size else 0.0
    sig = float(x.std()) if x.size else 1.0
    if sig < 1e-6:
        sig = 1.0
    return (x - mu) / sig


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
) -> np.ndarray:
    a = standardize(scores_a) if standardize_each else scores_a.astype(np.float32)
    b = standardize(scores_b) if standardize_each else scores_b.astype(np.float32)
    out = float(w_a) * a + float(w_b) * b
    if pop is not None and float(pop_alpha) != 0.0:
        p = standardize(pop) if standardize_each else pop.astype(np.float32)
        out = out + float(pop_alpha) * p
    return out.astype(np.float32)

