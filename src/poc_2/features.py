from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PopularityStats:
    item_count: dict[int, int]
    item_mean_rating: dict[int, float]
    user_count: dict[int, int]
    user_mean_rating: dict[int, float]


def compute_popularity_stats(train_ratings: pd.DataFrame) -> PopularityStats:
    item_count = train_ratings.groupby("item_id").size().astype(int).to_dict()
    user_count = train_ratings.groupby("user_id").size().astype(int).to_dict()

    item_mean_rating = train_ratings.groupby("item_id")["rating"].mean().astype(float).to_dict()
    user_mean_rating = train_ratings.groupby("user_id")["rating"].mean().astype(float).to_dict()

    return PopularityStats(
        item_count=item_count,
        item_mean_rating=item_mean_rating,
        user_count=user_count,
        user_mean_rating=user_mean_rating,
    )


def build_user_last_timestamp(train_ratings: pd.DataFrame) -> dict[int, int]:
    return train_ratings.groupby("user_id")["timestamp"].max().astype(int).to_dict()


def build_user_liked_history(
    train_ratings: pd.DataFrame,
    min_rating: float,
) -> dict[int, list[tuple[int, int]]]:
    """Return per-user list of (item_id, timestamp) for positives, sorted by time ascending."""

    pos = train_ratings[train_ratings["rating"] >= min_rating].sort_values(["user_id", "timestamp"])
    out: dict[int, list[tuple[int, int]]] = {}
    for user_id, group in pos.groupby("user_id"):
        out[int(user_id)] = [(int(i), int(t)) for i, t in zip(group["item_id"], group["timestamp"], strict=False)]
    return out


def genre_overlap_score(
    user_genre_pref: np.ndarray,
    item_genres: np.ndarray,
) -> float:
    """Cosine-like overlap for binary genre vectors."""

    if user_genre_pref.sum() == 0 or item_genres.sum() == 0:
        return 0.0
    return float((user_genre_pref * item_genres).sum() / (np.sqrt(user_genre_pref.sum()) * np.sqrt(item_genres.sum())))


def build_user_genre_profile(
    liked_history: list[tuple[int, int]],
    item_genre_matrix: dict[int, np.ndarray],
    now_ts: int,
    half_life_days: float,
    last_n: int,
) -> np.ndarray:
    """Time-decayed user genre preference vector from last N liked items."""

    if not liked_history:
        # 19 genres in MovieLens 100K
        any_item = next(iter(item_genre_matrix.values()))
        return np.zeros_like(any_item, dtype=np.float32)

    take = liked_history[-last_n:] if last_n > 0 else liked_history
    half_life_seconds = half_life_days * 86400.0
    if half_life_seconds <= 0:
        half_life_seconds = 1.0

    weights = []
    vectors = []
    for item_id, ts in take:
        vec = item_genre_matrix.get(item_id)
        if vec is None:
            continue
        age = max(0.0, float(now_ts - ts))
        w = 0.5 ** (age / half_life_seconds)
        weights.append(w)
        vectors.append(vec.astype(np.float32))

    if not vectors:
        any_item = next(iter(item_genre_matrix.values()))
        return np.zeros_like(any_item, dtype=np.float32)

    w = np.asarray(weights, dtype=np.float32)
    mat = np.stack(vectors, axis=0).astype(np.float32)
    profile = (w[:, None] * mat).sum(axis=0)
    return profile.astype(np.float32)

