from __future__ import annotations

from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))

import pandas as pd

from recsys.datasets.ml100k import load_items, load_ratings


def main() -> None:
    outputs_dir = repo_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(repo_root / "ml-100k")
    items = load_items(repo_root / "ml-100k")

    num_ratings = len(ratings)
    num_users = ratings["user_id"].nunique()
    num_items = ratings["item_id"].nunique()
    sparsity = 1.0 - (num_ratings / (num_users * num_items))

    summary = {
        "num_ratings": int(num_ratings),
        "num_users": int(num_users),
        "num_items": int(num_items),
        "sparsity": float(sparsity),
        "rating_min": float(ratings["rating"].min()),
        "rating_max": float(ratings["rating"].max()),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_median": float(ratings["rating"].median()),
    }

    out_txt = outputs_dir / "ml100k_summary.txt"
    out_csv = outputs_dir / "ml100k_rating_distribution.csv"

    pd.Series(summary).to_string(out_txt)
    ratings["rating"].value_counts().sort_index().to_csv(out_csv, header=["count"])

    print("Wrote:", out_txt)
    print("Wrote:", out_csv)
    print("Loaded items:", len(items))


if __name__ == "__main__":
    main()
