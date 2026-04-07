from __future__ import annotations

import argparse
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))

import numpy as np
import pandas as pd

from recsys.datasets.ml100k import load_split
from recsys.metrics import mean, ndcg_at_k, precision_at_k, recall_at_k
from recsys.models.mf_bpr import BPRMF, BPRMFConfig


def build_user_pos_items(df: pd.DataFrame, min_rating: float) -> dict[int, np.ndarray]:
    positives = df[df["rating"] >= min_rating]
    out: dict[int, np.ndarray] = {}
    for user_id, group in positives.groupby("user_id"):
        out[int(user_id)] = group["item_id"].astype("int32").to_numpy()
    return out


def build_user_seen_items(df: pd.DataFrame) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for user_id, group in df.groupby("user_id"):
        out[int(user_id)] = set(int(x) for x in group["item_id"].tolist())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="u1", help="MovieLens split name: u1..u5, ua, ub")
    parser.add_argument("--min-rating", type=float, default=4.0, help="Threshold for positive feedback")
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=200_000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    train, test = load_split(repo_root / "ml-100k", split_name=args.split)
    train_pos = build_user_pos_items(train, min_rating=args.min_rating)
    test_pos = build_user_pos_items(test, min_rating=args.min_rating)
    train_seen = build_user_seen_items(train)

    num_users = int(max(train["user_id"].max(), test["user_id"].max()))
    num_items = int(max(train["item_id"].max(), test["item_id"].max()))

    config = BPRMFConfig(
        num_factors=args.factors,
        learning_rate=args.lr,
        reg=args.reg,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
    )
    model = BPRMF(num_users=num_users, num_items=num_items, config=config)
    model.fit(train_pos)

    recalls = []
    precisions = []
    ndcgs = []

    evaluated_users = 0
    for user_id, rel_items_array in test_pos.items():
        relevant = set(int(x) for x in rel_items_array.tolist())
        if not relevant:
            continue
        evaluated_users += 1
        recs = model.recommend(user_id, k=args.k, exclude_items=train_seen.get(user_id, set()))
        recalls.append(recall_at_k(recs, relevant, args.k))
        precisions.append(precision_at_k(recs, relevant, args.k))
        ndcgs.append(ndcg_at_k(recs, relevant, args.k))

    metrics = {
        "split": args.split,
        "min_rating": args.min_rating,
        "k": args.k,
        "evaluated_users": evaluated_users,
        "recall@k": mean(recalls),
        "precision@k": mean(precisions),
        "ndcg@k": mean(ndcgs),
    }

    outputs_dir = repo_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    np.save(outputs_dir / f"bprmf_user_factors_{args.split}.npy", model.user_factors)
    np.save(outputs_dir / f"bprmf_item_factors_{args.split}.npy", model.item_factors)

    metrics_path = outputs_dir / f"bprmf_metrics_{args.split}.json"
    pd.Series(metrics).to_json(metrics_path, indent=2, force_ascii=False)
    print(metrics)
    print("Saved:", metrics_path)


if __name__ == "__main__":
    main()

