from __future__ import annotations

import math


def hit_at_k(rank_list: list[int], target_item: int, k: int) -> float:
    return 1.0 if target_item in rank_list[:k] else 0.0


def ndcg_at_k(rank_list: list[int], target_item: int, k: int) -> float:
    topk = rank_list[:k]
    if target_item not in topk:
        return 0.0
    rank = topk.index(target_item) + 1
    return 1.0 / math.log2(rank + 1)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

