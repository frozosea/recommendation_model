from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))

import pandas as pd

from poc_2.data import load_ml100k
from poc_2.explicit import ExplicitMFConfig
from poc_2.experiment import (
    EvalConfig,
    build_item_genre_matrix,
    train_and_eval_explicit_mf,
    train_and_eval_implicit_two_tower,
    train_and_eval_reranker,
)
from poc_2.implicit import ImplicitTwoTowerConfig
from poc_2.rerank import RerankerConfig
from poc_2.split import TimeSplitConfig, time_aware_split_per_user
from recsys.models.mf_bpr import BPRMF, BPRMFConfig


def baseline_bprmf(train: pd.DataFrame, test: pd.DataFrame, eval_k: int, min_rating_like: float) -> dict[str, float]:
    # Build positives by rating threshold
    train_pos = train[train["rating"] >= min_rating_like]
    user_pos = {}
    for user_id, g in train_pos.groupby("user_id"):
        user_pos[int(user_id)] = g["item_id"].astype("int32").to_numpy()

    num_users = int(max(train["user_id"].max(), test["user_id"].max()))
    num_items = int(max(train["item_id"].max(), test["item_id"].max()))
    model = BPRMF(num_users=num_users, num_items=num_items, config=BPRMFConfig(epochs=3, steps_per_epoch=30_000))
    model.fit(user_pos)

    train_seen = {int(u): set(int(x) for x in g["item_id"].tolist()) for u, g in train.groupby("user_id")}
    test_rel = {
        int(u): set(int(x) for x in g["item_id"].tolist())
        for u, g in test[test["rating"] >= min_rating_like].groupby("user_id")
    }

    from poc_2.metrics import mean, ndcg_at_k, precision_at_k, recall_at_k

    recalls = []
    precisions = []
    ndcgs = []
    evaluated = 0
    for user_id, rel in test_rel.items():
        if not rel:
            continue
        recs = model.recommend(user_id, k=eval_k, exclude_items=train_seen.get(user_id, set()))
        evaluated += 1
        recalls.append(recall_at_k(recs, rel, eval_k))
        precisions.append(precision_at_k(recs, rel, eval_k))
        ndcgs.append(ndcg_at_k(recs, rel, eval_k))
    return {"evaluated_users": evaluated, "recall@k": mean(recalls), "precision@k": mean(precisions), "ndcg@k": mean(ndcgs)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml100k-dir", default="ml-100k")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--min-like", type=float, default=4.0)
    parser.add_argument("--out", default="outputs/poc2_compare.json")
    parser.add_argument("--fast", action="store_true", help="Run a fast (low-iteration) comparison.")
    parser.add_argument("--two-tower-epochs", type=int, default=3)
    parser.add_argument("--two-tower-steps", type=int, default=60_000)
    parser.add_argument("--explicit-epochs", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=100)
    args = parser.parse_args()

    ratings, items, genres = load_ml100k(repo_root / args.ml100k_dir)
    train, test = time_aware_split_per_user(ratings, TimeSplitConfig(test_ratio=args.test_ratio))

    item_genres = build_item_genre_matrix(items, genres)
    num_users = int(max(ratings["user_id"].max(), 0))
    num_items = int(max(ratings["item_id"].max(), 0))

    eval_cfg = EvalConfig(k=args.k, min_rating_like=args.min_like)

    results: dict[str, dict[str, float]] = {}
    results["baseline_bprmf"] = baseline_bprmf(train, test, eval_k=args.k, min_rating_like=args.min_like)

    # improved implicit two-tower
    if args.fast:
        args.two_tower_epochs = 1
        args.two_tower_steps = 20_000
        args.explicit_epochs = 3
        args.candidate_k = min(args.candidate_k, 50)

    two_tower_cfg = ImplicitTwoTowerConfig(
        num_factors=64,
        epochs=args.two_tower_epochs,
        steps_per_epoch=args.two_tower_steps,
        use_genre_content=True,
        neg_uniform_ratio=0.6,
        neg_pop_ratio=0.3,
        neg_hard_ratio=0.1,
    )
    two_tower, m_two_tower = train_and_eval_implicit_two_tower(
        train=train,
        test=test,
        item_genres=item_genres,
        num_users=num_users,
        num_items=num_items,
        config=two_tower_cfg,
        eval_config=eval_cfg,
        apply_diversity=False,
    )
    results["implicit_two_tower"] = m_two_tower

    # two-tower + reranker + diversity + novelty
    m_rerank_plain = train_and_eval_reranker(
        train=train,
        test=test,
        item_genres=item_genres,
        two_tower=two_tower,
        reranker_config=RerankerConfig(
            candidate_k=args.candidate_k,
            top_k=args.k,
            pos_rating_threshold=args.min_like,
            neg_rating_threshold=3.0,
        ),
        eval_config=eval_cfg,
        apply_diversity=False,
        novelty_alpha=0.0,
    )
    results["reranker_gbdt"] = m_rerank_plain

    m_rerank_div = train_and_eval_reranker(
        train=train,
        test=test,
        item_genres=item_genres,
        two_tower=two_tower,
        reranker_config=RerankerConfig(
            candidate_k=args.candidate_k,
            top_k=args.k,
            pos_rating_threshold=args.min_like,
            neg_rating_threshold=3.0,
        ),
        eval_config=eval_cfg,
        apply_diversity=True,
        lambda_diversity=0.85,
        novelty_alpha=0.05,
    )
    results["reranker_gbdt_mmr_novelty"] = m_rerank_div

    # explicit MF rating prediction (RMSE)
    mf_cfg = ExplicitMFConfig(num_factors=64, epochs=args.explicit_epochs, learning_rate=0.01, reg=1e-3)
    _mf, m_mf = train_and_eval_explicit_mf(train, test, num_users=num_users, num_items=num_items, config=mf_cfg)
    results["explicit_mf_mse"] = m_mf

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
