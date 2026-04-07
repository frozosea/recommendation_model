from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))

import numpy as np
import pandas as pd
import torch

from poc_3.data import (
    LeaveOneOutSplit,
    build_item_genre_matrix,
    build_user_events,
    build_user_sequences,
    leave_one_out_split,
    load_ml100k_ratings_items,
    popularity_counts_from_train_sequences,
)
from poc_3.eval import hit_at_k, mean, ndcg_at_k
from poc_3.bert4rec import BERT4Rec, BERT4RecConfig, recommend_bert4rec, score_candidates_bert4rec, train_bert4rec
from poc_3.dcn_reranker import DCNReranker, DCNRerankerConfig, train_dcn_reranker
from poc_3.lightgcn import LightGCN, LightGCNConfig, build_norm_adj, train_lightgcn
from poc_3.neumf import NeuMF, NeuMFConfig, train_neumf
from poc_3.sasrec import SASRec, SASRecConfig, recommend_sasrec, score_candidates_sasrec, train_sasrec
from poc_2.features import build_user_last_timestamp, compute_popularity_stats


def eval_single_target(
    split: LeaveOneOutSplit,
    recommend_fn,
    k: int,
) -> dict[str, float]:
    hits = []
    ndcgs = []
    users = sorted(split.test.keys())
    for u in users:
        target = split.test[u]
        recs = recommend_fn(u, k)
        hits.append(hit_at_k(recs, target, k))
        ndcgs.append(ndcg_at_k(recs, target, k))
    return {"users": len(users), "hit@k": mean(hits), "ndcg@k": mean(ndcgs)}


def eval_single_target_sampled(
    split: LeaveOneOutSplit,
    score_fn,
    num_items: int,
    k: int,
    num_neg: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    hits = []
    ndcgs = []
    users = sorted(split.test.keys())
    for u in users:
        target = int(split.test[u])
        seen = set(split.train[u]) | {int(split.val[u]), int(split.test[u])}
        negs: list[int] = []
        while len(negs) < int(num_neg):
            it = int(rng.integers(1, num_items + 1))
            if it not in seen:
                negs.append(it)
        candidates = negs + [target]
        scores = score_fn(u, candidates)
        order = np.argsort(-scores)
        ranked = [candidates[int(ix)] for ix in order.tolist()]
        hits.append(hit_at_k(ranked, target, k))
        ndcgs.append(ndcg_at_k(ranked, target, k))
    return {"users": len(users), "hit@k": mean(hits), "ndcg@k": mean(ndcgs), "eval_neg": int(num_neg)}


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml100k-dir", default="ml-100k")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--preset", choices=["fast", "medium", "full"], default="fast")
    parser.add_argument("--fast", action="store_true", help="Alias for --preset fast")
    parser.add_argument("--min-like-rating", type=float, default=4.0, help="Use only rating>=this for sequences")
    parser.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    parser.add_argument("--skip-lightgcn", action="store_true", help="Skip LightGCN (slow in this PoC)")
    parser.add_argument("--skip-dcn", action="store_true", help="Skip DCN reranker stage")
    parser.add_argument("--eval-mode", choices=["full", "sampled", "both"], default="both")
    parser.add_argument("--eval-negatives", type=int, default=99, help="Negatives per user for sampled eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sas-epochs", type=int, default=None)
    parser.add_argument("--sas-dim", type=int, default=None)
    parser.add_argument("--sas-num-neg", type=int, default=None)
    parser.add_argument("--sas-batch-size", type=int, default=None)
    parser.add_argument("--sas-loss", choices=["bce", "bpr", "sampled_softmax"], default=None)
    parser.add_argument("--bert-epochs", type=int, default=None)
    parser.add_argument("--bert-variants", type=int, default=None)
    parser.add_argument("--bert-mask-prob", type=float, default=None)
    parser.add_argument("--bert-batch-size", type=int, default=None)
    parser.add_argument("--bert-mode", choices=["mlm", "next", "mixed"], default=None)
    parser.add_argument("--lg-epochs", type=int, default=None)
    parser.add_argument("--lg-steps", type=int, default=None)
    parser.add_argument("--neumf-epochs", type=int, default=None)
    parser.add_argument("--neumf-batch-size", type=int, default=None)
    parser.add_argument("--neumf-steps", type=int, default=None)
    parser.add_argument("--neumf-num-neg", type=int, default=None)
    parser.add_argument("--neumf-neg-pop-ratio", type=float, default=None)
    parser.add_argument("--out", default="outputs/poc3_compare.json")
    parser.add_argument("--candidates", type=int, default=100, help="Candidate set size for rerankers")
    args = parser.parse_args()

    if args.fast:
        args.preset = "fast"

    device = pick_device(args.device)
    ratings_all, items, genre_cols = load_ml100k_ratings_items(repo_root / args.ml100k_dir)
    num_users = int(ratings_all["user_id"].max())
    num_items = int(ratings_all["item_id"].max())

    split = leave_one_out_split(ratings_all, min_events=5, min_rating_like=args.min_like_rating)
    # keep both: positive-only sequences for temporal models, full ratings for stats/features
    user_events_pos = build_user_events(ratings_all[ratings_all["rating"] >= float(args.min_like_rating)].copy())
    user_events_all = build_user_events(ratings_all)

    # genre matrix for reranker and optional features
    item_genres = build_item_genre_matrix(items, genre_cols=genre_cols, num_items=num_items)
    pop_counts = popularity_counts_from_train_sequences(split.train, num_items=num_items)

    results: dict[str, dict[str, float]] = {}

    # preset configs
    if args.preset == "fast":
        sas_epochs, sas_samples = 2, 10
        bert_epochs, bert_variants = 2, 1
        lg_epochs, lg_steps, lg_layers = 1, 30, 2
        dcn_epochs = 1
        dcn_train_users = 300
    elif args.preset == "medium":
        sas_epochs, sas_samples = 6, 40
        bert_epochs, bert_variants = 8, 3
        # LightGCN is expensive in this PoC (propagate per batch); keep lighter by default.
        lg_epochs, lg_steps, lg_layers = 2, 120, 3
        dcn_epochs = 10
        dcn_train_users = None
    else:  # full
        sas_epochs, sas_samples = 12, None
        bert_epochs, bert_variants = 12, 5
        lg_epochs, lg_steps, lg_layers = 3, 250, 3
        dcn_epochs = 20
        dcn_train_users = None

    if args.sas_epochs is not None:
        sas_epochs = int(args.sas_epochs)
    sas_dim = 64 if args.sas_dim is None else int(args.sas_dim)
    sas_num_neg = (10 if args.preset != "fast" else 3) if args.sas_num_neg is None else int(args.sas_num_neg)
    sas_batch_size = 256 if args.sas_batch_size is None else int(args.sas_batch_size)
    sas_loss = "sampled_softmax" if args.sas_loss is None else str(args.sas_loss)
    if args.bert_epochs is not None:
        bert_epochs = int(args.bert_epochs)
    if args.bert_variants is not None:
        bert_variants = int(args.bert_variants)
    bert_mask_prob = 0.15 if args.bert_mask_prob is None else float(args.bert_mask_prob)
    bert_batch_size = 256 if args.bert_batch_size is None else int(args.bert_batch_size)
    bert_mode = "mixed" if args.bert_mode is None else str(args.bert_mode)
    if args.lg_epochs is not None:
        lg_epochs = int(args.lg_epochs)
    if args.lg_steps is not None:
        lg_steps = int(args.lg_steps)
    neumf_epochs = None if args.neumf_epochs is None else int(args.neumf_epochs)
    neumf_batch_size = None if args.neumf_batch_size is None else int(args.neumf_batch_size)
    neumf_steps = None if args.neumf_steps is None else int(args.neumf_steps)
    neumf_num_neg = None if args.neumf_num_neg is None else int(args.neumf_num_neg)
    neumf_neg_pop_ratio = None if args.neumf_neg_pop_ratio is None else float(args.neumf_neg_pop_ratio)

    # 1) SASRec
    sas_cfg = SASRecConfig(
        max_len=args.max_len,
        epochs=sas_epochs,
        dim=sas_dim,
        num_layers=2,
        max_samples_per_user=sas_samples,
        num_neg=sas_num_neg,
        loss=sas_loss,
        batch_size=sas_batch_size,
    )
    sas = SASRec(num_items=num_items, config=sas_cfg)
    sas = train_sasrec(sas, split.train, split.user_seen_train, sas_cfg, device=device)

    def sas_reco(u: int, k: int) -> list[int]:
        hist = split.train[u] + [split.val[u]]  # history up to test
        seen = set(hist)
        return recommend_sasrec(sas, hist, seen=seen, k=k, device=device)

    if args.eval_mode in {"full", "both"}:
        results["sasrec_full"] = eval_single_target(split, sas_reco, k=args.k)
    if args.eval_mode in {"sampled", "both"}:
        results["sasrec_sampled"] = eval_single_target_sampled(
            split,
            score_fn=lambda u, cand: score_candidates_sasrec(
                sas, split.train[u] + [split.val[u]], candidates=cand, device=device
            ),
            num_items=num_items,
            k=args.k,
            num_neg=args.eval_negatives,
            seed=args.seed,
        )

    # NeuMF / NCF (general CF baseline)
    neumf_cfg = NeuMFConfig(
        epochs=(5 if args.preset == "fast" else (8 if args.preset == "medium" else 25))
        if neumf_epochs is None
        else neumf_epochs,
        batch_size=(2048 if args.preset != "fast" else 4096) if neumf_batch_size is None else neumf_batch_size,
        steps_per_epoch=None if neumf_steps is None else neumf_steps,
        num_neg=4 if neumf_num_neg is None else neumf_num_neg,
        neg_pop_ratio=0.0 if neumf_neg_pop_ratio is None else neumf_neg_pop_ratio,
    )
    user_pos_cf: dict[int, list[int]] = {u: list(set(seq)) for u, seq in split.train.items()}
    neumf = NeuMF(num_users=num_users, num_items=num_items, config=neumf_cfg)
    neumf = train_neumf(neumf, user_pos_cf, num_items=num_items, config=neumf_cfg, device=device)

    def neumf_reco(u: int, k: int) -> list[int]:
        hist = split.train[u] + [split.val[u]]
        seen = set(hist)
        return neumf.recommend(u, seen=seen, k=k, device=device)

    def neumf_score(u: int, cand: list[int]) -> np.ndarray:
        neumf.eval()
        uu = torch.full((len(cand),), u, dtype=torch.long, device=device)
        ii = torch.tensor(cand, dtype=torch.long, device=device)
        return neumf(uu, ii).detach().cpu().numpy().astype(np.float32)

    if args.eval_mode in {"full", "both"}:
        results["neumf_full"] = eval_single_target(split, neumf_reco, k=args.k)
    if args.eval_mode in {"sampled", "both"}:
        results["neumf_sampled"] = eval_single_target_sampled(
            split,
            score_fn=neumf_score,
            num_items=num_items,
            k=args.k,
            num_neg=args.eval_negatives,
            seed=args.seed,
        )

    # 2) BERT4Rec
    bert_cfg = BERT4RecConfig(
        max_len=args.max_len,
        epochs=bert_epochs,
        dim=64,
        num_layers=2,
        variants_per_user=bert_variants,
        mode=bert_mode,
        max_samples_per_user=sas_samples,
        tie_weights=False,
        mask_prob=bert_mask_prob,
        batch_size=bert_batch_size,
    )
    bert = BERT4Rec(num_items=num_items, config=bert_cfg)
    bert = train_bert4rec(bert, split.train, bert_cfg, device=device)

    def bert_reco(u: int, k: int) -> list[int]:
        hist = split.train[u] + [split.val[u]]
        seen = set(hist)
        return recommend_bert4rec(bert, hist, seen=seen, k=k, device=device)

    if args.eval_mode in {"full", "both"}:
        results["bert4rec_full"] = eval_single_target(split, bert_reco, k=args.k)
    if args.eval_mode in {"sampled", "both"}:
        results["bert4rec_sampled"] = eval_single_target_sampled(
            split,
            score_fn=lambda u, cand: score_candidates_bert4rec(
                bert, split.train[u] + [split.val[u]], candidates=cand, device=device
            ),
            num_items=num_items,
            k=args.k,
            num_neg=args.eval_negatives,
            seed=args.seed,
        )

    # 3) LightGCN (on implicit train interactions from sequences)
    lg = None
    user_out_np = None
    item_out_np = None
    if not args.skip_lightgcn:
        user_pos: dict[int, list[int]] = {u: list(set(seq)) for u, seq in split.train.items()}
        pairs = []
        for u, items_u in user_pos.items():
            for it in items_u:
                pairs.append((u, it))
        norm_adj = build_norm_adj(num_users, num_items, pairs)
        lg_cfg = LightGCNConfig(
            dim=64,
            num_layers=lg_layers,
            epochs=lg_epochs,
            batch_size=2048 if args.preset != "fast" else 1024,
            steps_per_epoch=lg_steps,
        )
        lg = LightGCN(num_users=num_users, num_items=num_items, norm_adj=norm_adj, config=lg_cfg)
        lg = train_lightgcn(lg, user_pos, num_items=num_items, config=lg_cfg, device=device)

        def lg_reco(u: int, k: int) -> list[int]:
            hist = split.train[u] + [split.val[u]]
            seen = set(hist)
            return lg.recommend(u, seen=seen, k=k)

        if args.eval_mode in {"full", "both"}:
            results["lightgcn_full"] = eval_single_target(split, lg_reco, k=args.k)
        if args.eval_mode in {"sampled", "both"}:
            lg.eval()
            user_out, item_out = lg.propagate()
            user_out_np = user_out.detach().cpu().numpy()
            item_out_np = item_out.detach().cpu().numpy()

            def lg_score(u: int, cand: list[int]) -> np.ndarray:
                uvec = user_out_np[u]
                mat = item_out_np[np.asarray(cand, dtype=np.int32)]
                return (mat * uvec[None, :]).sum(axis=1).astype(np.float32)

            results["lightgcn_sampled"] = eval_single_target_sampled(
                split,
                score_fn=lg_score,
                num_items=num_items,
                k=args.k,
                num_neg=args.eval_negatives,
                seed=args.seed,
            )

    # 4) DCN reranker on top of LightGCN candidates
    # Train reranker on *retrieval candidates* for next-item at validation step (pos=val item).
    # This is closer to production: the reranker sees the same distribution it will rerank.

    # Build train statistics from train part only (avoid using future interactions).
    # Use per-user cutoff timestamps based on *positive* training history, but include all ratings <= cutoff.
    train_rows = []
    for u in sorted(split.val.keys()):
        train_len = len(split.train[u])
        if train_len <= 0:
            continue
        pos_events = user_events_pos.get(u)
        all_events = user_events_all.get(u)
        if not pos_events or not all_events:
            continue
        # cutoff at last training positive event
        train_end_ts = int(pos_events[train_len - 1][1]) if train_len - 1 < len(pos_events) else int(pos_events[-1][1])
        for it, ts, r in all_events:
            if int(ts) <= train_end_ts:
                train_rows.append((u, it, ts, r))
    train_df = pd.DataFrame(train_rows, columns=["user_id", "item_id", "timestamp", "rating"])
    stats = compute_popularity_stats(train_df)
    user_last_ts = build_user_last_timestamp(train_df)
    now_ts_global = int(train_df["timestamp"].max()) if not train_df.empty else int(ratings_all["timestamp"].max())

    def genre_overlap(user_id: int, item_id: int, hist: list[int]) -> float:
        if not hist:
            return 0.0
        mat = np.stack([item_genres[i].astype(np.float32) for i in hist], axis=0)
        prof = mat.mean(axis=0)
        g = item_genres[item_id].astype(np.float32)
        num = float((prof * g).sum())
        den = float(np.sqrt((prof * prof).sum()) * np.sqrt((g * g).sum()) + 1e-8)
        return num / den

    def numeric_feats(user_id: int, item_id: int, base_score: float, now_ts: int, hist: list[int]) -> np.ndarray:
        pop = float(pop_counts[item_id])
        item_mean = float(stats.item_mean_rating.get(item_id, 0.0))
        user_mean = float(stats.user_mean_rating.get(user_id, 0.0))
        user_act = float(len(hist))
        last_ts = float(user_last_ts.get(user_id, now_ts))
        recency_days = float(max(0, now_ts - last_ts) / 86400.0)
        g_ov = float(genre_overlap(user_id, item_id, hist))
        return np.asarray([base_score, pop, item_mean, user_mean, user_act, recency_days, g_ov], dtype=np.float32)

    if lg is None or args.skip_dcn:
        out_path = repo_root / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Saved:", out_path)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    lg.eval()
    user_out, item_out = lg.propagate()
    user_out_np = user_out.detach().cpu().numpy()
    item_out_np = item_out.detach().cpu().numpy()

    def lg_score(u: int, it: int) -> float:
        return float((user_out_np[u] * item_out_np[it]).sum())

    # Candidate-based training for next-item (val)
    rows = []
    train_users = sorted(split.val.keys())
    if dcn_train_users is not None:
        train_users = train_users[: int(dcn_train_users)]

    rng = np.random.default_rng(42)
    for u in train_users:
        hist = split.train[u]
        if not hist:
            continue
        now_ts = user_events_pos[u][len(hist) - 1][1]
        seen = set(hist)
        cand = lg.recommend(u, seen=seen, k=args.candidates)
        pos_item = split.val[u]
        if pos_item not in cand and pos_item not in seen:
            cand = cand + [pos_item]

        # downsample negatives to keep class balance
        negs = [it for it in cand if it != pos_item and it not in seen]
        if len(negs) > 20:
            negs = [int(x) for x in rng.choice(np.asarray(negs, dtype=np.int32), size=20, replace=False).tolist()]
        cand_train = [pos_item] + negs

        for it in cand_train:
            if it in seen:
                continue
            base = lg_score(u, it)
            gvec = item_genres[it].astype(np.float32)
            feats = numeric_feats(u, it, base, now_ts=now_ts, hist=hist)
            y = 1 if it == pos_item else 0
            rows.append((u, it, gvec, feats, y))

    dcn_cfg = DCNRerankerConfig(epochs=dcn_epochs, batch_size=512 if args.preset == "fast" else 1024)
    dcn = DCNReranker(num_users=num_users, num_items=num_items, num_genres=len(genre_cols), config=dcn_cfg)
    dcn = train_dcn_reranker(dcn, rows, dcn_cfg, device=device)
    dcn.eval()

    @torch.no_grad()
    def dcn_reco(u: int, k: int) -> list[int]:
        hist = split.train[u] + [split.val[u]]
        seen = set(hist)
        cand = lg.recommend(u, seen=seen, k=args.candidates)
        if not cand:
            return []
        now_ts = user_events_pos[u][len(hist) - 1][1]
        base_scores = [lg_score(u, it) for it in cand]
        gmat = np.stack([item_genres[it].astype(np.float32) for it in cand], axis=0)
        fmat = np.stack(
            [numeric_feats(u, it, base, now_ts=now_ts, hist=hist) for it, base in zip(cand, base_scores, strict=False)],
            axis=0,
        )

        uu = torch.full((len(cand),), u, dtype=torch.long, device=device)
        ii = torch.tensor(cand, dtype=torch.long, device=device)
        gg = torch.tensor(gmat, dtype=torch.float32, device=device)
        ff = torch.tensor(fmat, dtype=torch.float32, device=device)
        logits = dcn(uu, ii, gg, ff).detach().cpu().numpy()
        order = np.argsort(-logits)[:k]
        return [cand[int(ix)] for ix in order.tolist()]

    results["dcn_reranker_over_lightgcn"] = eval_single_target(split, dcn_reco, k=args.k)

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
