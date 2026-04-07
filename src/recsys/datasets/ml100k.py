from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_ratings(ml100k_dir: str | Path) -> pd.DataFrame:
    """Load MovieLens 100K ratings.

    Expects `u.data` with columns: user_id, item_id, rating, timestamp (tab-separated).
    Returns a DataFrame with dtypes optimized for common analysis.
    """

    ml100k_dir = Path(ml100k_dir)
    path = ml100k_dir / "u.data"
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    df["user_id"] = df["user_id"].astype("int32")
    df["item_id"] = df["item_id"].astype("int32")
    df["rating"] = df["rating"].astype("float32")
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def load_ratings_file(path: str | Path) -> pd.DataFrame:
    """Load a MovieLens 100K ratings file (u.data, u1.base, u1.test, ...)."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    df["user_id"] = df["user_id"].astype("int32")
    df["item_id"] = df["item_id"].astype("int32")
    df["rating"] = df["rating"].astype("float32")
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def load_split(ml100k_dir: str | Path, split_name: str = "u1") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load provided MovieLens 100K train/test split (e.g., u1..u5, ua, ub)."""

    ml100k_dir = Path(ml100k_dir)
    base_path = ml100k_dir / f"{split_name}.base"
    test_path = ml100k_dir / f"{split_name}.test"
    return load_ratings_file(base_path), load_ratings_file(test_path)


def load_items(ml100k_dir: str | Path) -> pd.DataFrame:
    """Load MovieLens 100K item metadata (`u.item`) (minimal fields)."""

    ml100k_dir = Path(ml100k_dir)
    path = ml100k_dir / "u.item"
    if not path.exists():
        raise FileNotFoundError(f"Missing items file: {path}")

    # MovieLens u.item is pipe-separated, latin-1 encoded, with 24 columns (incl. 19 genre flags).
    df = pd.read_csv(path, sep="|", header=None, encoding="latin-1")
    # Keep only a few commonly used fields for EDA; the rest are genre indicator columns.
    df = df.rename(
        columns={
            0: "item_id",
            1: "title",
            2: "release_date",
            4: "imdb_url",
        }
    )
    cols = [c for c in ["item_id", "title", "release_date", "imdb_url"] if c in df.columns]
    df = df[cols].copy()
    df["item_id"] = df["item_id"].astype("int32")
    return df


def load_genres(ml100k_dir: str | Path) -> list[str]:
    ml100k_dir = Path(ml100k_dir)
    path = ml100k_dir / "u.genre"
    if not path.exists():
        raise FileNotFoundError(f"Missing genres file: {path}")

    genres = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        name = line.split("|", 1)[0].strip()
        if name:
            genres.append(name)
    return genres


def load_items_with_genres(ml100k_dir: str | Path) -> pd.DataFrame:
    """Load MovieLens 100K items + 19 genre indicator columns."""

    ml100k_dir = Path(ml100k_dir)
    path = ml100k_dir / "u.item"
    if not path.exists():
        raise FileNotFoundError(f"Missing items file: {path}")

    genre_names = load_genres(ml100k_dir)
    if len(genre_names) != 19:
        raise ValueError(f"Expected 19 genres, got {len(genre_names)}")

    base_cols = ["item_id", "title", "release_date", "video_release_date", "imdb_url"]
    genre_cols = genre_names
    names = base_cols + genre_cols

    df = pd.read_csv(path, sep="|", header=None, encoding="latin-1", names=names)
    df["item_id"] = df["item_id"].astype("int32")
    for g in genre_cols:
        df[g] = df[g].astype("int8")
    return df


def load_users(ml100k_dir: str | Path) -> pd.DataFrame:
    """Load MovieLens 100K user demographics (`u.user`)."""

    ml100k_dir = Path(ml100k_dir)
    path = ml100k_dir / "u.user"
    if not path.exists():
        raise FileNotFoundError(f"Missing users file: {path}")

    df = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    df["user_id"] = df["user_id"].astype("int32")
    df["age"] = df["age"].astype("int16")
    return df
