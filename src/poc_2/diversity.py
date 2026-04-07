from __future__ import annotations

import numpy as np


def item_genre_similarity(item_a: np.ndarray, item_b: np.ndarray) -> float:
    """Jaccard similarity for binary genre vectors."""

    a = item_a > 0
    b = item_b > 0
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return inter / union


def mmr_rerank(
    candidates: list[int],
    relevance_scores: dict[int, float],
    item_genres: dict[int, np.ndarray],
    k: int,
    lambda_diversity: float = 0.8,
) -> list[int]:
    """Maximal Marginal Relevance reranking using genre similarity as diversity signal."""

    if k <= 0:
        return []
    if not candidates:
        return []

    selected: list[int] = []
    remaining = candidates.copy()

    while remaining and len(selected) < k:
        best_item = None
        best_score = -1e30

        for item in remaining:
            rel = float(relevance_scores.get(item, -1e9))
            if not selected:
                score = rel
            else:
                sims = []
                g_item = item_genres.get(item)
                if g_item is None:
                    sims = [0.0]
                else:
                    for s in selected:
                        g_sel = item_genres.get(s)
                        sims.append(item_genre_similarity(g_item, g_sel) if g_sel is not None else 0.0)
                max_sim = max(sims) if sims else 0.0
                score = lambda_diversity * rel - (1.0 - lambda_diversity) * max_sim

            if score > best_score:
                best_score = score
                best_item = item

        if best_item is None:
            break

        selected.append(best_item)
        remaining.remove(best_item)

    return selected


def novelty_adjust_scores(
    relevance_scores: dict[int, float],
    item_popularity: dict[int, int],
    alpha: float = 0.0,
) -> dict[int, float]:
    """Penalize popular items to encourage novelty.

    score' = score - alpha * log(1 + popularity)
    """

    if alpha <= 0:
        return dict(relevance_scores)

    out: dict[int, float] = {}
    for item, s in relevance_scores.items():
        pop = float(item_popularity.get(item, 0))
        out[item] = float(s - alpha * np.log1p(pop))
    return out

