from __future__ import annotations

from pathlib import Path

import pandas as pd


def _densify_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, int], dict[int, int]]:
    """Map raw ids -> contiguous 1..N ids for embeddings/sampling.

    Returns (new_df, user_map, item_map) where maps are {raw_id: dense_id}.
    """

    users_raw = df["user_id"].astype("int64")
    items_raw = df["item_id"].astype("int64")
    u_codes, u_uniques = pd.factorize(users_raw, sort=True)
    i_codes, i_uniques = pd.factorize(items_raw, sort=True)
    out = df.copy()
    out["user_id"] = (u_codes.astype("int32") + 1)
    out["item_id"] = (i_codes.astype("int32") + 1)
    user_map = {int(raw): int(idx + 1) for idx, raw in enumerate(u_uniques.tolist())}
    item_map = {int(raw): int(idx + 1) for idx, raw in enumerate(i_uniques.tolist())}
    return out, user_map, item_map


def load_ml1m_ratings(ml1m_dir: str | Path, *, densify: bool = True) -> tuple[pd.DataFrame, dict[int, int] | None, dict[int, int] | None]:
    """Load MovieLens 1M ratings (`ratings.dat` with '::' separator)."""

    ml1m_dir = Path(ml1m_dir)
    path = ml1m_dir / "ratings.dat"
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")

    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    df["user_id"] = df["user_id"].astype("int32")
    df["item_id"] = df["item_id"].astype("int32")
    df["rating"] = df["rating"].astype("float32")
    df["timestamp"] = df["timestamp"].astype("int64")

    if not densify:
        return df, None, None
    df2, umap, imap = _densify_ids(df)
    return df2, umap, imap


def load_ml20m_ratings(ml20m_dir: str | Path, *, densify: bool = True) -> tuple[pd.DataFrame, dict[int, int] | None, dict[int, int] | None]:
    """Load MovieLens 20M ratings (`ratings.csv`)."""

    ml20m_dir = Path(ml20m_dir)
    path = ml20m_dir / "ratings.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")

    df = pd.read_csv(path)
    # standardize column names
    df = df.rename(columns={"userId": "user_id", "movieId": "item_id"})
    df = df[["user_id", "item_id", "rating", "timestamp"]].copy()
    df["user_id"] = df["user_id"].astype("int32")
    df["item_id"] = df["item_id"].astype("int32")
    df["rating"] = df["rating"].astype("float32")
    df["timestamp"] = df["timestamp"].astype("int64")

    if not densify:
        return df, None, None
    df2, umap, imap = _densify_ids(df)
    return df2, umap, imap

