from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))

import numpy as np
import torch

from poc_3.bert4rec import BERT4Rec, BERT4RecConfig, score_candidates_bert4rec, train_bert4rec
from poc_3.data import leave_one_out_split, load_ml100k_ratings_items, popularity_counts_from_train_sequences
from poc_3.neumf import NeuMF, NeuMFConfig, train_neumf
from poc_3.sasrec import SASRec, SASRecConfig, score_candidates_sasrec, train_sasrec
from poc_4.data import iterative_kcore_filter
from poc_4.ensemble import ensemble_scores, log_pop_prior
from poc_4.eval import SampledEvalConfig, sampled_ranking_eval
from poc_4.hard_negs import HardNegMiningConfig, mine_hard_negatives
from recsys.datasets.movielens import load_ml1m_ratings, load_ml20m_ratings


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def score_candidates_neumf(model: NeuMF, user_id: int, candidates: list[int], device: torch.device) -> np.ndarray:
    if not candidates:
        return np.zeros((0,), dtype=np.float32)
    model.eval()
    uu = torch.full((len(candidates),), int(user_id), dtype=torch.long, device=device)
    ii = torch.tensor(candidates, dtype=torch.long, device=device)
    return model(uu, ii).detach().cpu().numpy().astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ml100k", "ml1m", "ml20m"], default="ml100k")
    p.add_argument("--data-dir", default=None, help="Dataset directory (default depends on --dataset)")
    p.add_argument("--ml100k-dir", default=None, help="Deprecated alias for --data-dir when --dataset=ml100k")
    p.add_argument("--preset", choices=["fast", "medium", "full"], default="fast")
    p.add_argument("--min-like-rating", type=float, default=4.0)
    p.add_argument("--min-user-pos", type=int, default=5, help="k-core filter on positives (users)")
    p.add_argument("--min-item-pos", type=int, default=5, help="k-core filter on positives (items)")
    p.add_argument("--no-kcore", action="store_true")
    p.add_argument("--eval-negatives", type=int, default=99)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-neumf", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    p.add_argument("--skip-sasrec", action="store_true")

    # training budgets (cheap defaults)
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--neumf-epochs", type=int, default=None)
    p.add_argument("--neumf-steps", type=int, default=None)
    p.add_argument("--neumf-batch-size", type=int, default=None)
    p.add_argument("--neumf-num-neg", type=int, default=4)
    p.add_argument("--neumf-neg-pop-ratio", type=float, default=0.3)
    p.add_argument("--neumf-neg-hard-ratio", type=float, default=0.0)
    p.add_argument("--neumf-dropout", type=float, default=0.05)
    p.add_argument("--neumf-reg", type=float, default=5e-5)
    p.add_argument("--neumf-lr", type=float, default=1e-3)
    p.add_argument("--mine-hard-negs", action="store_true", help="Mine hard negatives from trained NeuMF then fine-tune")
    p.add_argument("--hard-mine-mode", choices=["pool", "full"], default="pool")
    p.add_argument("--hard-pop-top", type=int, default=300)
    p.add_argument("--hard-rand-pool", type=int, default=700)
    p.add_argument("--hard-k", type=int, default=100)
    p.add_argument("--hard-skip-top", type=int, default=0, help="Skip top-N when mining hard negatives (reduce false negatives)")
    p.add_argument("--neumf-hard-epochs", type=int, default=None)
    p.add_argument("--neumf-hard-steps", type=int, default=None)
    p.add_argument("--neumf-hard-lr", type=float, default=None)

    p.add_argument("--bert-epochs", type=int, default=None)
    p.add_argument("--bert-variants", type=int, default=None)
    p.add_argument("--bert-dropout", type=float, default=0.1)
    p.add_argument("--bert-mask-prob", type=float, default=0.15)
    p.add_argument("--bert-mode", choices=["next", "mixed", "mlm"], default="next")
    p.add_argument("--bert-tie-weights", action="store_true")
    p.add_argument("--bert-batch-size", type=int, default=None)
    p.add_argument("--bert-max-samples-per-user", type=int, default=None, help="Cap next-item samples per user (speed)")

    p.add_argument("--sas-epochs", type=int, default=None)
    p.add_argument("--sas-num-neg", type=int, default=20)
    p.add_argument("--sas-loss", choices=["sampled_softmax", "bpr", "bce"], default="sampled_softmax")
    p.add_argument("--sas-batch-size", type=int, default=None)
    p.add_argument("--sas-normalize", action="store_true")
    p.add_argument("--sas-temperature", type=float, default=1.0)

    # cheap inference tricks
    p.add_argument("--pop-alpha", type=float, default=0.0, help="popularity prior weight in ensemble")
    p.add_argument("--ensemble", action="store_true", help="Evaluate NeuMF+BERT ensemble")
    p.add_argument("--w-neumf", type=float, default=0.5)
    p.add_argument("--w-bert", type=float, default=0.5)
    p.add_argument("--ens-method", choices=["zscore", "raw", "sigmoid", "rank"], default="zscore")
    p.add_argument("--ens-temp-neumf", type=float, default=1.0)
    p.add_argument("--ens-temp-bert", type=float, default=1.0)
    p.add_argument("--ens-no-standardize", action="store_true", help="Disable per-list standardization (except method=zscore)")
    p.add_argument("--sweep-ensemble", action="store_true", help="Grid search ensemble weights (no retrain)")
    p.add_argument("--w-step", type=float, default=0.1)
    p.add_argument("--pop-alpha-grid", default="0.0")
    p.add_argument("--sweep-temps", action="store_true", help="Also sweep ensemble temperatures")
    p.add_argument("--temp-grid-neumf", default="0.7,0.9,1.0,1.1,1.3")
    p.add_argument("--temp-grid-bert", default="0.7,0.9,1.0,1.1,1.3")

    p.add_argument("--out", default="outputs/poc4_results.json")
    args = p.parse_args()

    device = pick_device(args.device)
    preset = str(args.preset)

    # preset defaults (can override by passing explicit flags)
    if preset == "fast":
        neumf_epochs = 5
        neumf_steps = 500
        neumf_batch = 512
        bert_epochs = 2
        bert_variants = 1
        bert_batch = 256
        sas_epochs = 4
        sas_batch = 256
    elif preset == "medium":
        neumf_epochs = 10
        neumf_steps = 2000
        neumf_batch = 1024
        bert_epochs = 20
        bert_variants = 8
        bert_batch = 256
        sas_epochs = 20
        sas_batch = 256
    else:
        neumf_epochs = 20
        neumf_steps = 8000
        neumf_batch = 2048
        bert_epochs = 60
        bert_variants = 12
        bert_batch = 512
        sas_epochs = 60
        sas_batch = 512

    if args.neumf_epochs is not None:
        neumf_epochs = int(args.neumf_epochs)
    if args.neumf_steps is not None:
        neumf_steps = int(args.neumf_steps)
    if args.neumf_batch_size is not None:
        neumf_batch = int(args.neumf_batch_size)
    if args.bert_epochs is not None:
        bert_epochs = int(args.bert_epochs)
    if args.bert_variants is not None:
        bert_variants = int(args.bert_variants)
    if args.bert_batch_size is not None:
        bert_batch = int(args.bert_batch_size)
    if args.sas_epochs is not None:
        sas_epochs = int(args.sas_epochs)
    if args.sas_batch_size is not None:
        sas_batch = int(args.sas_batch_size)

    ds = str(args.dataset)
    data_dir = args.data_dir
    if data_dir is None:
        if args.ml100k_dir is not None:
            data_dir = args.ml100k_dir
        else:
            data_dir = {"ml100k": "ml-100k", "ml1m": "ml-1m", "ml20m": "ml-20m"}[ds]

    if ds == "ml100k":
        ratings, _items, _genre_cols = load_ml100k_ratings_items(repo_root / str(data_dir))
    elif ds == "ml1m":
        ratings, _umap, _imap = load_ml1m_ratings(repo_root / str(data_dir), densify=True)
    else:
        ratings, _umap, _imap = load_ml20m_ratings(repo_root / str(data_dir), densify=True)
    if not args.no_kcore:
        ratings = iterative_kcore_filter(
            ratings,
            min_like_rating=float(args.min_like_rating),
            min_user_pos=int(args.min_user_pos),
            min_item_pos=int(args.min_item_pos),
        )

    num_users = int(ratings["user_id"].max())
    num_items = int(ratings["item_id"].max())

    split = leave_one_out_split(ratings, min_events=5, min_rating_like=float(args.min_like_rating))
    pop_counts = popularity_counts_from_train_sequences(split.train, num_items=num_items)

    eval_cfg = SampledEvalConfig(k=int(args.k), num_neg=int(args.eval_negatives), seed=int(args.seed))
    results: dict[str, dict[str, float]] = {}

    # NeuMF
    neumf = None
    if not args.skip_neumf:
        print("Train: NeuMF")
        neumf_cfg = NeuMFConfig(
            epochs=int(neumf_epochs),
            steps_per_epoch=int(neumf_steps),
            batch_size=int(neumf_batch),
            num_neg=int(args.neumf_num_neg),
            neg_pop_ratio=float(args.neumf_neg_pop_ratio),
            neg_hard_ratio=0.0,
            dropout=float(args.neumf_dropout),
            reg=float(args.neumf_reg),
            lr=float(args.neumf_lr),
        )
        user_pos_cf: dict[int, list[int]] = {u: list(set(seq)) for u, seq in split.train.items()}
        user_seen_all: dict[int, set[int]] = {
            u: set(seq) | {int(split.val[u]), int(split.test[u])} for u, seq in split.train.items()
        }
        neumf = NeuMF(num_users=num_users, num_items=num_items, config=neumf_cfg)
        neumf = train_neumf(neumf, user_pos_cf, num_items=num_items, config=neumf_cfg, device=device, user_seen=user_seen_all)

        results["neumf_sampled"] = sampled_ranking_eval(
            split,
            score_fn=lambda u, _hist, cand: score_candidates_neumf(neumf, u, cand, device=device),
            num_items=num_items,
            config=eval_cfg,
        )

        if args.mine_hard_negs:
            hard_ratio = float(args.neumf_neg_hard_ratio)
            if hard_ratio <= 0:
                raise SystemExit("--mine-hard-negs requires --neumf-neg-hard-ratio > 0")

            print("Mine: hard negatives (from NeuMF)")
            mine_mode = str(args.hard_mine_mode)
            if mine_mode == "full":
                skip = max(0, int(args.hard_skip_top))
                want = int(args.hard_k) + skip
                hard_negs = {
                    int(u): neumf.recommend(int(u), seen=user_seen_all[int(u)], k=want, device=device)[skip:]
                    for u in sorted(user_seen_all.keys())
                }
            else:
                histories = {u: (split.train[u] + [int(split.val[u]), int(split.test[u])]) for u in split.train.keys()}
                mine_cfg = HardNegMiningConfig(
                    pop_top=int(args.hard_pop_top),
                    rand_pool=int(args.hard_rand_pool),
                    hard_k=int(args.hard_k),
                    skip_top=int(args.hard_skip_top),
                    seed=int(args.seed),
                )
                hard_negs = mine_hard_negatives(
                    users=sorted(histories.keys()),
                    histories=histories,
                    num_items=num_items,
                    pop_counts=pop_counts,
                    score_fn=lambda u, _hist, cand: score_candidates_neumf(neumf, u, cand, device=device),
                    config=mine_cfg,
                )

            # fine-tune
            hard_epochs = int(args.neumf_hard_epochs) if args.neumf_hard_epochs is not None else max(1, int(neumf_epochs // 2))
            hard_steps = int(args.neumf_hard_steps) if args.neumf_hard_steps is not None else int(neumf_steps)
            hard_lr = float(args.neumf_hard_lr) if args.neumf_hard_lr is not None else float(neumf_cfg.lr) * 0.5
            neumf_cfg_hard = NeuMFConfig(
                gmf_dim=neumf_cfg.gmf_dim,
                mlp_dim=neumf_cfg.mlp_dim,
                mlp_layers=neumf_cfg.mlp_layers,
                dropout=neumf_cfg.dropout,
                lr=hard_lr,
                reg=neumf_cfg.reg,
                batch_size=neumf_cfg.batch_size,
                epochs=hard_epochs,
                steps_per_epoch=hard_steps,
                seed=neumf_cfg.seed,
                num_neg=neumf_cfg.num_neg,
                neg_pop_ratio=neumf_cfg.neg_pop_ratio,
                neg_pop_power=neumf_cfg.neg_pop_power,
                neg_hard_ratio=hard_ratio,
            )
            neumf = train_neumf(
                neumf,
                user_pos_cf,
                num_items=num_items,
                config=neumf_cfg_hard,
                device=device,
                user_seen=user_seen_all,
                hard_negs_by_user=hard_negs,
            )

            results["neumf_hard_sampled"] = sampled_ranking_eval(
                split,
                score_fn=lambda u, _hist, cand: score_candidates_neumf(neumf, u, cand, device=device),
                num_items=num_items,
                config=eval_cfg,
            )

    # BERT4Rec
    bert = None
    if not args.skip_bert:
        print("Train: BERT4Rec")
        bert_cfg = BERT4RecConfig(
            max_len=int(args.max_len),
            epochs=int(bert_epochs),
            dim=64,
            num_layers=2,
            variants_per_user=int(bert_variants),
            mode=str(args.bert_mode),
            max_samples_per_user=int(args.bert_max_samples_per_user) if args.bert_max_samples_per_user is not None else None,
            tie_weights=bool(args.bert_tie_weights),
            dropout=float(args.bert_dropout),
            mask_prob=float(args.bert_mask_prob),
            batch_size=int(bert_batch),
        )
        bert = BERT4Rec(num_items=num_items, config=bert_cfg)
        bert = train_bert4rec(bert, split.train, bert_cfg, device=device)

        results["bert4rec_sampled"] = sampled_ranking_eval(
            split,
            score_fn=lambda u, hist, cand: score_candidates_bert4rec(bert, history=hist, candidates=cand, device=device),
            num_items=num_items,
            config=eval_cfg,
        )

    # SASRec
    sas = None
    if not args.skip_sasrec:
        print("Train: SASRec")
        sas_cfg = SASRecConfig(
            max_len=int(args.max_len),
            epochs=int(sas_epochs),
            dim=64,
            num_layers=2,
            max_samples_per_user=None,
            num_neg=int(args.sas_num_neg),
            loss=str(args.sas_loss),
            batch_size=int(sas_batch),
            normalize=bool(args.sas_normalize),
            temperature=float(args.sas_temperature),
        )
        sas = SASRec(num_items=num_items, config=sas_cfg)
        sas = train_sasrec(sas, split.train, split.user_seen_train, sas_cfg, device=device)

        results["sasrec_sampled"] = sampled_ranking_eval(
            split,
            score_fn=lambda u, hist, cand: score_candidates_sasrec(sas, history=hist, candidates=cand, device=device),
            num_items=num_items,
            config=eval_cfg,
        )

    if args.ensemble:
        if neumf is None or bert is None:
            raise SystemExit("--ensemble requires NeuMF and BERT4Rec (do not pass --skip-neumf/--skip-bert)")
        w_neumf = float(args.w_neumf)
        w_bert = float(args.w_bert)
        pop_alpha = float(args.pop_alpha)
        ens_method = str(args.ens_method)
        std_each = not bool(args.ens_no_standardize)
        t1 = float(args.ens_temp_neumf)
        t2 = float(args.ens_temp_bert)

        def score_ens(u: int, hist: list[int], cand: list[int]) -> np.ndarray:
            s1 = score_candidates_neumf(neumf, u, cand, device=device)
            s2 = score_candidates_bert4rec(bert, history=hist, candidates=cand, device=device)
            pop = log_pop_prior(cand, pop_counts)
            return ensemble_scores(
                s1,
                s2,
                w_a=w_neumf,
                w_b=w_bert,
                pop=pop,
                pop_alpha=pop_alpha,
                standardize_each=std_each,
                method=ens_method,
                temp_a=t1,
                temp_b=t2,
            )

        key = f"ensemble_{ens_method}_neumf{w_neumf:.2f}_bert{w_bert:.2f}_pop{pop_alpha:.3f}_t{t1:.2f},{t2:.2f}_std{int(std_each)}"
        results[key] = sampled_ranking_eval(split, score_fn=score_ens, num_items=num_items, config=eval_cfg)

    if args.sweep_ensemble:
        if neumf is None or bert is None:
            raise SystemExit("--sweep-ensemble requires NeuMF and BERT4Rec (do not pass --skip-neumf/--skip-bert)")
        step = float(args.w_step)
        if step <= 0 or step > 1:
            raise SystemExit("--w-step must be in (0,1]")
        pop_alphas = [float(x) for x in str(args.pop_alpha_grid).split(",") if x.strip()]
        sweep_temps = bool(args.sweep_temps)
        t1_list = [float(x) for x in str(args.temp_grid_neumf).split(",") if x.strip()]
        t2_list = [float(x) for x in str(args.temp_grid_bert).split(",") if x.strip()]
        if not sweep_temps:
            t1_list = [float(args.ens_temp_neumf)]
            t2_list = [float(args.ens_temp_bert)]

        best_by_ndcg = None
        best_by_hit = None
        print("Sweep: ensemble")
        ens_method = str(args.ens_method)
        std_each = not bool(args.ens_no_standardize)
        # precompute candidates + base model scores once (huge speedup for sweeps)
        users = sorted(split.test.keys())
        cached: list[tuple[int, list[int], int, np.ndarray, np.ndarray, np.ndarray]] = []
        for u in users:
            target = int(split.test[u])
            history = split.train[u] + [int(split.val[u])]
            seen = set(history) | {target}
            rng = np.random.default_rng(int(eval_cfg.seed) + int(u) * 1_000_003) if bool(eval_cfg.fixed_per_user) else np.random.default_rng(int(eval_cfg.seed))
            negs: list[int] = []
            while len(negs) < int(eval_cfg.num_neg):
                it = int(rng.integers(1, int(num_items) + 1))
                if it not in seen:
                    negs.append(it)
            candidates = negs + [target]
            s1 = score_candidates_neumf(neumf, int(u), candidates, device=device)
            s2 = score_candidates_bert4rec(bert, history=history, candidates=candidates, device=device)
            pop = log_pop_prior(candidates, pop_counts)
            cached.append((int(u), candidates, target, s1, s2, pop))

        def fast_eval(w_neumf: float, w_bert: float, pop_alpha: float, t1: float, t2: float) -> dict[str, float]:
            hits: list[float] = []
            ndcgs: list[float] = []
            k = int(eval_cfg.k)
            for _u, candidates, target, s1, s2, pop in cached:
                scores = ensemble_scores(
                    s1,
                    s2,
                    w_a=float(w_neumf),
                    w_b=float(w_bert),
                    pop=pop,
                    pop_alpha=float(pop_alpha),
                    standardize_each=std_each,
                    method=ens_method,
                    temp_a=float(t1),
                    temp_b=float(t2),
                )
                target_score = float(scores[-1])
                rank = int(1 + int(np.sum(scores > target_score)))
                if rank <= k:
                    hits.append(1.0)
                    ndcgs.append(1.0 / math.log2(rank + 1))
                else:
                    hits.append(0.0)
                    ndcgs.append(0.0)
            return {"users": len(cached), "hit@k": float(np.mean(hits)), "ndcg@k": float(np.mean(ndcgs)), "eval_neg": int(eval_cfg.num_neg)}

        for t1 in t1_list:
            for t2 in t2_list:
                w = 0.0
                while w <= 1.000001:
                    w_neumf = float(w)
                    w_bert = float(1.0 - w_neumf)
                    for pop_alpha in pop_alphas:
                        key = (
                            f"ens_grid_{ens_method}_neumf{w_neumf:.2f}_bert{w_bert:.2f}"
                            f"_pop{pop_alpha:.3f}_t{t1:.2f},{t2:.2f}_std{int(std_each)}"
                        )
                        m = fast_eval(w_neumf=w_neumf, w_bert=w_bert, pop_alpha=pop_alpha, t1=float(t1), t2=float(t2))
                        results[key] = m
                        nd = float(m.get("ndcg@k", 0.0))
                        ht = float(m.get("hit@k", 0.0))
                        if best_by_ndcg is None or nd > best_by_ndcg[0]:
                            best_by_ndcg = (nd, key)
                        if best_by_hit is None or ht > best_by_hit[0]:
                            best_by_hit = (ht, key)
                    w += step

        if best_by_ndcg is not None:
            results["best_ensemble_by_ndcg"] = {"key": best_by_ndcg[1], "ndcg@k": float(best_by_ndcg[0])}
        if best_by_hit is not None:
            results["best_ensemble_by_hit"] = {"key": best_by_hit[1], "hit@k": float(best_by_hit[0])}

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
