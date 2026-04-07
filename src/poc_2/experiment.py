from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from poc_2.diversity import mmr_rerank, novelty_adjust_scores
from poc_2.explicit import ExplicitMF, ExplicitMFConfig
from poc_2.features import (
    PopularityStats,
    build_user_genre_profile,
    build_user_last_timestamp,
    build_user_liked_history,
    compute_popularity_stats,
)
from poc_2.implicit import ImplicitTwoTower, ImplicitTwoTowerConfig
from poc_2.metrics import mean, ndcg_at_k, precision_at_k, recall_at_k
from poc_2.rerank import GradientBoostingReranker, RerankerConfig


@dataclass(frozen=True)
class EvalConfig:
    k: int = 10
    min_rating_like: float = 4.0


def build_item_genre_matrix(items_with_genres: pd.DataFrame, genre_names: list[str]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for row in items_with_genres[["item_id", *genre_names]].itertuples(index=False):
        item_id = int(row[0])
        vec = np.asarray(row[1:], dtype=np.int8)
        out[item_id] = vec
    return out


def build_user_seen(train: pd.DataFrame) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for user_id, group in train.groupby("user_id"):
        out[int(user_id)] = set(int(x) for x in group["item_id"].tolist())
    return out


def build_user_test_relevant(test: pd.DataFrame, min_rating_like: float) -> dict[int, set[int]]:
    pos = test[test["rating"] >= min_rating_like]
    out: dict[int, set[int]] = {}
    for user_id, group in pos.groupby("user_id"):
        out[int(user_id)] = set(int(x) for x in group["item_id"].tolist())
    return out


def eval_topk(
    recommend_fn,
    users: list[int],
    relevant: dict[int, set[int]],
    k: int,
) -> dict[str, float]:
    recalls = []
    precisions = []
    ndcgs = []
    evaluated = 0

    for user_id in users:
        rel = relevant.get(user_id, set())
        if not rel:
            continue
        recs = recommend_fn(user_id, k)
        evaluated += 1
        recalls.append(recall_at_k(recs, rel, k))
        precisions.append(precision_at_k(recs, rel, k))
        ndcgs.append(ndcg_at_k(recs, rel, k))

    return {
        "evaluated_users": evaluated,
        "recall@k": mean(recalls),
        "precision@k": mean(precisions),
        "ndcg@k": mean(ndcgs),
    }


def train_and_eval_implicit_two_tower(
    train: pd.DataFrame,
    test: pd.DataFrame,
    item_genres: dict[int, np.ndarray],
    num_users: int,
    num_items: int,
    config: ImplicitTwoTowerConfig,
    eval_config: EvalConfig,
    apply_diversity: bool = False,
    lambda_diversity: float = 0.8,
    novelty_alpha: float = 0.0,
) -> tuple[ImplicitTwoTower, dict[str, float]]:
    stats = compute_popularity_stats(train)
    user_seen = build_user_seen(train)
    relevant = build_user_test_relevant(test, min_rating_like=eval_config.min_rating_like)
    user_last_ts = build_user_last_timestamp(train)
    now_ts_global = int(train["timestamp"].max())

    # positives for training
    train_pos = build_user_liked_history(train, min_rating=eval_config.min_rating_like)
    user_pos_items = {u: np.asarray([i for i, _t in pairs], dtype=np.int32) for u, pairs in train_pos.items()}

    model = ImplicitTwoTower(
        num_users=num_users,
        num_items=num_items,
        num_genres=len(next(iter(item_genres.values()))) if item_genres else 19,
        item_genres=item_genres,
        item_popularity=stats.item_count,
        config=config,
    )
    model.fit(user_pos_items)

    users = sorted(relevant.keys())

    def recommend(user_id: int, k: int) -> list[int]:
        hist = train_pos.get(user_id, [])
        now_ts = int(user_last_ts.get(user_id, now_ts_global))
        base = model.recommend_now(
            user_id,
            k=max(k, 100),
            liked_history=hist,
            now_ts=now_ts,
            exclude_items=user_seen.get(user_id, set()),
        )
        if not (apply_diversity or novelty_alpha > 0):
            return base[:k]
        scores = {i: model.score_now(user_id, i, liked_history=hist, now_ts=now_ts) for i in base}
        scores = novelty_adjust_scores(scores, stats.item_count, alpha=novelty_alpha)
        if apply_diversity:
            return mmr_rerank(base, scores, item_genres, k=k, lambda_diversity=lambda_diversity)
        return sorted(base, key=lambda i: scores.get(i, -1e9), reverse=True)[:k]

    metrics = eval_topk(recommend, users, relevant, k=eval_config.k)
    return model, metrics


def train_and_eval_explicit_mf(
    train: pd.DataFrame,
    test: pd.DataFrame,
    num_users: int,
    num_items: int,
    config: ExplicitMFConfig,
) -> tuple[ExplicitMF, dict[str, float]]:
    model = ExplicitMF(num_users=num_users, num_items=num_items, config=config)
    model.fit(train)
    rmse = model.rmse(test)
    return model, {"rmse": rmse}


def train_and_eval_reranker(
    train: pd.DataFrame,
    test: pd.DataFrame,
    item_genres: dict[int, np.ndarray],
    two_tower: ImplicitTwoTower,
    reranker_config: RerankerConfig,
    eval_config: EvalConfig,
    half_life_days: float = 30.0,
    last_n: int = 50,
    apply_diversity: bool = True,
    lambda_diversity: float = 0.85,
    novelty_alpha: float = 0.0,
) -> dict[str, float]:
    stats = compute_popularity_stats(train)
    user_seen = build_user_seen(train)
    relevant = build_user_test_relevant(test, min_rating_like=eval_config.min_rating_like)
    users = sorted(relevant.keys())

    user_last_ts = build_user_last_timestamp(train)
    liked_hist = build_user_liked_history(train, min_rating=eval_config.min_rating_like)
    now_ts = int(train["timestamp"].max())

    def base_score_now(user_id: int, item_id: int) -> float:
        hist = liked_hist.get(user_id, [])
        user_now = int(user_last_ts.get(user_id, now_ts))
        return float(two_tower.score_now(user_id, item_id, liked_history=hist, now_ts=user_now))

    user_genre_profiles: dict[int, np.ndarray] = {}
    for user_id in users:
        hist = liked_hist.get(user_id, [])
        user_now = int(user_last_ts.get(user_id, now_ts))
        user_genre_profiles[user_id] = build_user_genre_profile(
            hist,
            item_genres,
            now_ts=user_now,
            half_life_days=half_life_days,
            last_n=last_n,
        )

    # build candidates for reranker training:
    # candidate set for evaluation (exclude seen)
    candidates_eval: dict[int, list[int]] = {}
    base_scores: dict[tuple[int, int], float] = {}

    for user_id in users:
        hist = liked_hist.get(user_id, [])
        user_now = int(user_last_ts.get(user_id, now_ts))
        cand_eval = two_tower.recommend_now(
            user_id,
            k=reranker_config.candidate_k,
            liked_history=hist,
            now_ts=user_now,
            exclude_items=user_seen.get(user_id, set()),
        )
        candidates_eval[user_id] = cand_eval
        for item_id in cand_eval:
            base_scores[(user_id, item_id)] = base_score_now(user_id, item_id)

    reranker = GradientBoostingReranker(reranker_config)
    reranker.fit_from_ratings(
        train_ratings=train,
        base_score_fn=base_score_now,
        stats=stats,
        user_last_ts=user_last_ts,
        user_genre_profiles=user_genre_profiles,
        item_genre_matrix=item_genres,
    )

    def recommend(user_id: int, k: int) -> list[int]:
        cand = candidates_eval[user_id]
        prof = user_genre_profiles[user_id]
        proba = reranker.predict_proba_pairs(
            user_id=user_id,
            item_ids=cand,
            base_scores=base_scores,
            stats=stats,
            user_last_ts=user_last_ts,
            user_genre_profile=prof,
            item_genre_matrix=item_genres,
            now_ts=now_ts,
        )
        if not proba:
            return cand[:k]
        scores = novelty_adjust_scores(proba, stats.item_count, alpha=novelty_alpha)
        ranked = sorted(cand, key=lambda i: scores.get(i, -1e9), reverse=True)
        if apply_diversity:
            return mmr_rerank(ranked, scores, item_genres, k=k, lambda_diversity=lambda_diversity)
        return ranked[:k]

    return eval_topk(recommend, users, relevant, k=eval_config.k)
