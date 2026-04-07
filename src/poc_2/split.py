from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeSplitConfig:
    test_ratio: float = 0.2
    min_train_interactions: int = 5
    min_test_interactions: int = 1


def time_aware_split_per_user(
    ratings: pd.DataFrame,
    config: TimeSplitConfig = TimeSplitConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-aware split: per-user, sort by timestamp and take the latest interactions as test."""

    required = {"user_id", "item_id", "rating", "timestamp"}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings missing columns: {sorted(missing)}")

    ratings = ratings.sort_values(["user_id", "timestamp"], ascending=[True, True])

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _user_id, group in ratings.groupby("user_id", sort=False):
        n = len(group)
        if n < (config.min_train_interactions + config.min_test_interactions):
            # fall back to all-train to avoid empty users
            train_parts.append(group)
            continue

        n_test = max(config.min_test_interactions, int(round(n * config.test_ratio)))
        n_test = min(n_test, n - config.min_train_interactions)
        n_train = n - n_test

        train_parts.append(group.iloc[:n_train])
        test_parts.append(group.iloc[n_train:])

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0].copy()
    return train, test

