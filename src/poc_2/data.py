from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.datasets.ml100k import load_genres, load_items_with_genres, load_ratings


def load_ml100k(ml100k_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load MovieLens 100K ratings + items-with-genres + genre names."""

    ml100k_dir = Path(ml100k_dir)
    ratings = load_ratings(ml100k_dir)
    items = load_items_with_genres(ml100k_dir)
    genres = load_genres(ml100k_dir)
    return ratings, items, genres


def ensure_timestamp_datetime(ratings: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" not in ratings.columns:
        raise ValueError("ratings must include `timestamp` column")
    out = ratings.copy()
    out["timestamp_dt"] = pd.to_datetime(out["timestamp"], unit="s", utc=True)
    return out

