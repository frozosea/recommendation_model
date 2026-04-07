from __future__ import annotations

import pandas as pd


def implicit_pos_df(ratings: pd.DataFrame, min_like_rating: float) -> pd.DataFrame:
    pos = ratings[ratings["rating"] >= float(min_like_rating)].copy()
    return pos[["user_id", "item_id", "timestamp", "rating"]].reset_index(drop=True)


def iterative_kcore_filter(
    ratings: pd.DataFrame,
    min_like_rating: float,
    min_user_pos: int = 1,
    min_item_pos: int = 1,
    max_iters: int = 20,
) -> pd.DataFrame:
    """Filter dataset to users/items with at least K positive interactions.

    This is a common offline-eval trick to reduce cold/sparse entities and can improve metrics
    without changing model compute. It does change dataset composition, so report it clearly.
    """

    df = ratings.copy()
    for _ in range(int(max_iters)):
        pos = implicit_pos_df(df, min_like_rating=min_like_rating)
        user_pos = pos.groupby("user_id").size()
        item_pos = pos.groupby("item_id").size()

        keep_users = set(user_pos[user_pos >= int(min_user_pos)].index.astype(int).tolist())
        keep_items = set(item_pos[item_pos >= int(min_item_pos)].index.astype(int).tolist())

        before = len(df)
        df = df[df["user_id"].isin(keep_users) & df["item_id"].isin(keep_items)].copy()
        after = len(df)
        if after == before:
            break
    return df.reset_index(drop=True)

