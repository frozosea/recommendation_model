from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poc_3.eval import hit_at_k, mean, ndcg_at_k
from poc_3.data import LeaveOneOutSplit


@dataclass(frozen=True)
class SampledEvalConfig:
    k: int = 10
    num_neg: int = 99
    seed: int = 42


def sampled_ranking_eval(
    split: LeaveOneOutSplit,
    score_fn,
    num_items: int,
    config: SampledEvalConfig = SampledEvalConfig(),
) -> dict[str, float]:
    """Evaluate leave-one-out with sampled negatives (NCF-style).

    score_fn(user_id, history, candidates) -> np.ndarray scores for candidates
    """

    rng = np.random.default_rng(int(config.seed))
    hits = []
    ndcgs = []
    users = sorted(split.test.keys())
    for u in users:
        target = int(split.test[u])
        history = split.train[u] + [int(split.val[u])]
        seen = set(history) | {target}

        negs: list[int] = []
        while len(negs) < int(config.num_neg):
            it = int(rng.integers(1, int(num_items) + 1))
            if it not in seen:
                negs.append(it)

        candidates = negs + [target]
        scores = score_fn(int(u), history, candidates).astype(np.float32)
        order = np.argsort(-scores)
        ranked = [candidates[int(ix)] for ix in order.tolist()]
        hits.append(hit_at_k(ranked, target, int(config.k)))
        ndcgs.append(ndcg_at_k(ranked, target, int(config.k)))

    return {"users": len(users), "hit@k": mean(hits), "ndcg@k": mean(ndcgs), "eval_neg": int(config.num_neg)}

