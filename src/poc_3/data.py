from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.datasets.ml100k import load_items_with_genres, load_ratings


@dataclass(frozen=True)
class LeaveOneOutSplit:
    train: dict[int, list[int]]
    val: dict[int, int]
    test: dict[int, int]
    user_seen_train: dict[int, set[int]]


def load_ml100k_ratings_items(ml100k_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    ml100k_dir = Path(ml100k_dir)
    ratings = load_ratings(ml100k_dir)
    items = load_items_with_genres(ml100k_dir)
    # genre columns are all columns after the first 5 base fields
    genre_cols = list(items.columns[5:])
    return ratings, items, genre_cols


def build_user_sequences(ratings: pd.DataFrame) -> dict[int, list[int]]:
    ratings = ratings.sort_values(["user_id", "timestamp"], ascending=[True, True])
    seqs: dict[int, list[int]] = {}
    for user_id, g in ratings.groupby("user_id", sort=False):
        seqs[int(user_id)] = [int(x) for x in g["item_id"].tolist()]
    return seqs


def build_user_events(ratings: pd.DataFrame) -> dict[int, list[tuple[int, int, float]]]:
    """Return per-user list of (item_id, timestamp, rating) sorted by time."""

    ratings = ratings.sort_values(["user_id", "timestamp"], ascending=[True, True])
    out: dict[int, list[tuple[int, int, float]]] = {}
    for user_id, g in ratings.groupby("user_id", sort=False):
        out[int(user_id)] = [
            (int(it), int(ts), float(r))
            for it, ts, r in zip(g["item_id"].tolist(), g["timestamp"].tolist(), g["rating"].tolist(), strict=False)
        ]
    return out


def leave_one_out_split(
    ratings: pd.DataFrame,
    min_events: int = 5,
    min_rating_like: float | None = None,
) -> LeaveOneOutSplit:
    """Classic sequential split per user: last -> test, second last -> val."""

    if min_rating_like is not None:
        ratings = ratings[ratings["rating"] >= float(min_rating_like)].copy()

    seqs = build_user_sequences(ratings)
    train: dict[int, list[int]] = {}
    val: dict[int, int] = {}
    test: dict[int, int] = {}
    seen: dict[int, set[int]] = {}

    for user_id, seq in seqs.items():
        if len(seq) < max(3, min_events):
            continue
        train_seq = seq[:-2]
        val_item = seq[-2]
        test_item = seq[-1]

        train[user_id] = train_seq
        val[user_id] = val_item
        test[user_id] = test_item
        seen[user_id] = set(train_seq)

    return LeaveOneOutSplit(train=train, val=val, test=test, user_seen_train=seen)


def build_implicit_interactions(
    ratings: pd.DataFrame,
    min_rating_like: float = 4.0,
) -> pd.DataFrame:
    """Implicit positive interactions from explicit ratings."""

    pos = ratings[ratings["rating"] >= min_rating_like].copy()
    return pos[["user_id", "item_id", "timestamp"]].reset_index(drop=True)


def build_item_genre_matrix(
    items: pd.DataFrame,
    genre_cols: list[str],
    num_items: int,
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for row in items[["item_id", *genre_cols]].itertuples(index=False):
        item_id = int(row[0])
        vec = np.asarray(row[1:], dtype=np.int8)
        out[item_id] = vec
    # fill missing with zeros
    zero = np.zeros((len(genre_cols),), dtype=np.int8)
    for item_id in range(1, num_items + 1):
        out.setdefault(item_id, zero)
    return out


def popularity_counts_from_train_sequences(train: dict[int, list[int]], num_items: int) -> np.ndarray:
    counts = np.zeros((num_items + 1,), dtype=np.int64)
    for seq in train.values():
        for item in seq:
            counts[item] += 1
    return counts
