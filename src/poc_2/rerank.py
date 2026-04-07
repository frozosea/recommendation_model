from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from poc_2.features import PopularityStats, genre_overlap_score


@dataclass(frozen=True)
class RerankerConfig:
    candidate_k: int = 100
    top_k: int = 10
    pos_rating_threshold: float = 4.0
    neg_rating_threshold: float = 3.0
    max_train_users: int | None = None
    random_state: int = 42
    max_neg_per_pos: int = 5


def build_pair_features(
    user_id: int,
    item_id: int,
    base_score: float,
    stats: PopularityStats,
    user_last_ts: dict[int, int],
    now_ts: int,
    user_genre_profile: np.ndarray,
    item_genres: np.ndarray,
) -> list[float]:
    pop = float(stats.item_count.get(item_id, 0))
    item_mean = float(stats.item_mean_rating.get(item_id, 0.0))
    user_mean = float(stats.user_mean_rating.get(user_id, 0.0))
    user_act = float(stats.user_count.get(user_id, 0))

    last_ts = float(user_last_ts.get(user_id, now_ts))
    recency_days = float(max(0, now_ts - last_ts) / 86400.0)

    g_overlap = genre_overlap_score(user_genre_profile, item_genres)

    return [base_score, pop, item_mean, user_mean, user_act, recency_days, g_overlap]


class GradientBoostingReranker:
    def __init__(self, config: RerankerConfig):
        self.config = config
        self.model = GradientBoostingClassifier(random_state=config.random_state)

    def fit(
        self,
        train_ratings: pd.DataFrame,
        candidates: dict[int, list[int]],
        base_scores: dict[tuple[int, int], float],
        stats: PopularityStats,
        user_last_ts: dict[int, int],
        user_genre_profiles: dict[int, np.ndarray],
        item_genre_matrix: dict[int, np.ndarray],
    ) -> None:
        # NOTE: This candidate-based training treats "unseen" as negative and may hurt recall on future positives.
        # Prefer `fit_from_ratings()` for a cleaner implicit-learning setup.
        like_th = self.config.pos_rating_threshold
        train_like = train_ratings[train_ratings["rating"] >= like_th]
        liked_pairs = set((int(u), int(i)) for u, i in train_like[["user_id", "item_id"]].itertuples(index=False))

        now_ts = int(train_ratings["timestamp"].max())

        rng = np.random.default_rng(self.config.random_state)
        X: list[list[float]] = []
        y: list[int] = []

        user_ids = list(candidates.keys())
        if self.config.max_train_users is not None:
            user_ids = user_ids[: self.config.max_train_users]

        for user_id in user_ids:
            prof = user_genre_profiles.get(user_id)
            if prof is None:
                continue

            X_pos: list[list[float]] = []
            X_neg: list[list[float]] = []

            for item_id in candidates[user_id]:
                item_g = item_genre_matrix.get(item_id)
                if item_g is None:
                    continue
                base = float(base_scores.get((user_id, item_id), 0.0))
                feats = build_pair_features(user_id, item_id, base, stats, user_last_ts, now_ts, prof, item_g)
                if (user_id, item_id) in liked_pairs:
                    X_pos.append(feats)
                else:
                    X_neg.append(feats)

            if not X_pos:
                continue

            max_negs = max(1, int(self.config.max_neg_per_pos) * len(X_pos))
            if len(X_neg) > max_negs:
                idx = rng.choice(len(X_neg), size=max_negs, replace=False)
                X_neg = [X_neg[int(i)] for i in idx.tolist()]

            X.extend(X_pos)
            y.extend([1] * len(X_pos))
            X.extend(X_neg)
            y.extend([0] * len(X_neg))

        if not X:
            raise ValueError("No training features for reranker")

        self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32))

    def fit_from_ratings(
        self,
        train_ratings: pd.DataFrame,
        base_score_fn,
        stats: PopularityStats,
        user_last_ts: dict[int, int],
        user_genre_profiles: dict[int, np.ndarray],
        item_genre_matrix: dict[int, np.ndarray],
    ) -> None:
        """Train reranker using only *labeled* (rated) pairs.

        Positive: rating >= pos_rating_threshold
        Negative: rating <= neg_rating_threshold
        Neutral ratings in between are ignored.

        This avoids incorrectly labeling "unobserved" items as negatives.
        """

        pos_th = float(self.config.pos_rating_threshold)
        neg_th = float(self.config.neg_rating_threshold)
        if neg_th >= pos_th:
            raise ValueError("neg_rating_threshold must be < pos_rating_threshold")

        now_ts = int(train_ratings["timestamp"].max())
        rng = np.random.default_rng(self.config.random_state)

        X: list[list[float]] = []
        y: list[int] = []

        user_ids = sorted(user_genre_profiles.keys())
        if self.config.max_train_users is not None:
            user_ids = user_ids[: self.config.max_train_users]

        for user_id in user_ids:
            prof = user_genre_profiles.get(user_id)
            if prof is None:
                continue
            df_u = train_ratings[train_ratings["user_id"] == user_id]
            if df_u.empty:
                continue

            pos_items = df_u[df_u["rating"] >= pos_th]["item_id"].astype(int).tolist()
            neg_items = df_u[df_u["rating"] <= neg_th]["item_id"].astype(int).tolist()
            if not pos_items or not neg_items:
                continue

            # downsample negatives per user
            max_negs = max(1, int(self.config.max_neg_per_pos) * len(pos_items))
            if len(neg_items) > max_negs:
                idx = rng.choice(len(neg_items), size=max_negs, replace=False)
                neg_items = [neg_items[int(i)] for i in idx.tolist()]

            for item_id in pos_items:
                item_g = item_genre_matrix.get(item_id)
                if item_g is None:
                    continue
                base = float(base_score_fn(user_id, item_id))
                X.append(build_pair_features(user_id, item_id, base, stats, user_last_ts, now_ts, prof, item_g))
                y.append(1)

            for item_id in neg_items:
                item_g = item_genre_matrix.get(item_id)
                if item_g is None:
                    continue
                base = float(base_score_fn(user_id, item_id))
                X.append(build_pair_features(user_id, item_id, base, stats, user_last_ts, now_ts, prof, item_g))
                y.append(0)

        if len(set(y)) < 2:
            raise ValueError("Reranker training requires both positive and negative labels")

        self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32))

    def predict_proba_pairs(
        self,
        user_id: int,
        item_ids: list[int],
        base_scores: dict[tuple[int, int], float],
        stats: PopularityStats,
        user_last_ts: dict[int, int],
        user_genre_profile: np.ndarray,
        item_genre_matrix: dict[int, np.ndarray],
        now_ts: int,
    ) -> dict[int, float]:
        X = []
        kept = []
        for item_id in item_ids:
            item_g = item_genre_matrix.get(item_id)
            if item_g is None:
                continue
            base = float(base_scores.get((user_id, item_id), 0.0))
            X.append(build_pair_features(user_id, item_id, base, stats, user_last_ts, now_ts, user_genre_profile, item_g))
            kept.append(item_id)

        if not X:
            return {}

        probs = self.model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
        return {int(i): float(p) for i, p in zip(kept, probs, strict=False)}


def feature_names() -> list[str]:
    return [
        "base_score",
        "item_popularity",
        "item_mean_rating",
        "user_mean_rating",
        "user_activity",
        "user_recency_days",
        "genre_overlap",
    ]
