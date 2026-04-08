from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HardNegMiningConfig:
    pop_top: int = 300
    rand_pool: int = 700
    hard_k: int = 100
    skip_top: int = 0
    seed: int = 42


def build_candidate_pool(
    user_id: int,
    num_items: int,
    seen: set[int],
    pop_counts: np.ndarray,
    config: HardNegMiningConfig,
) -> list[int]:
    """Candidate pool = top popular + random, excluding seen."""

    candidates: list[int] = []

    # popular
    pop_top = int(config.pop_top)
    if pop_top > 0:
        # argsort once per call, ok for ML-100K size
        # pop_counts includes index 0
        order = np.argsort(-pop_counts)[1 : pop_top + 1]
        for it in order.tolist():
            it = int(it)
            if it not in seen:
                candidates.append(it)

    # random
    rand_pool = int(config.rand_pool)
    if rand_pool > 0:
        rng = np.random.default_rng(int(config.seed) + int(user_id) * 1_000_003)
        while len(candidates) < (pop_top + rand_pool):
            it = int(rng.integers(1, int(num_items) + 1))
            if it in seen:
                continue
            candidates.append(it)

    # de-dup, keep order
    uniq = []
    seen_local = set()
    for it in candidates:
        if it in seen_local:
            continue
        seen_local.add(it)
        uniq.append(int(it))
    return uniq


def mine_hard_negatives(
    users: list[int],
    histories: dict[int, list[int]],
    num_items: int,
    pop_counts: np.ndarray,
    score_fn,
    config: HardNegMiningConfig = HardNegMiningConfig(),
) -> dict[int, list[int]]:
    """Mine hard negatives per user from current model scores.

    score_fn(user_id, history, candidates)->np.ndarray scores
    """

    out: dict[int, list[int]] = {}
    for u in users:
        hist = histories.get(int(u), [])
        if not hist:
            continue
        seen = set(hist)
        pool = build_candidate_pool(int(u), num_items=num_items, seen=seen, pop_counts=pop_counts, config=config)
        if not pool:
            continue
        scores = score_fn(int(u), hist, pool).astype(np.float32)
        skip = max(0, int(config.skip_top))
        k = max(0, int(config.hard_k))
        if k == 0:
            continue
        order = np.argsort(-scores)
        start = min(skip, int(order.size))
        end = min(start + k, int(order.size))
        top_idx = order[start:end]
        out[int(u)] = [int(pool[int(ix)]) for ix in top_idx.tolist()]
    return out
