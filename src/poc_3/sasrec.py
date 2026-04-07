from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SASRecConfig:
    max_len: int = 50
    dim: int = 64
    num_heads: int = 2
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 10
    seed: int = 42
    num_neg: int = 1
    max_samples_per_user: int | None = None
    loss: str = "sampled_softmax"  # "bce" | "bpr" | "sampled_softmax"
    normalize: bool = False
    temperature: float = 1.0


class SASRec(nn.Module):
    def __init__(self, num_items: int, config: SASRecConfig):
        super().__init__()
        self.num_items = int(num_items)
        self.config = config
        self.item_emb = nn.Embedding(self.num_items + 2, config.dim, padding_idx=0)  # 0 pad
        self.pos_emb = nn.Embedding(config.max_len, config.dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.num_heads,
            dim_feedforward=config.dim * 4,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.dropout = nn.Dropout(config.dropout)
        self.layer_norm = nn.LayerNorm(config.dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, L) item ids padded with 0"""

        device = seq.device
        bsz, seqlen = seq.shape
        pos = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)

        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.dropout(self.layer_norm(x))

        # causal mask: prevent attending to future positions
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=device), diagonal=1).bool()

        # key padding mask: True for pad tokens
        key_padding_mask = seq.eq(0)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        return h  # (B, L, D)

    def score_last(self, seq: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Score candidates using last position representation.

        seq: (B, L) padded
        items: (B,) or (B, C)
        """

        h = self.forward(seq)
        last = h[:, -1, :]  # (B, D)
        item_vec = self.item_emb(items)  # (B, D) or (B, C, D)
        if bool(self.config.normalize):
            last = F.normalize(last, dim=-1)
            item_vec = F.normalize(item_vec, dim=-1)
        if item_vec.dim() == 2:
            scores = (last * item_vec).sum(dim=-1)
        else:
            scores = torch.einsum("bd,bcd->bc", last, item_vec)
        t = float(getattr(self.config, "temperature", 1.0))
        if t <= 0:
            t = 1.0
        return scores / t


def pad_left(seq: list[int], max_len: int) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


def generate_sasrec_samples(
    train_sequences: dict[int, list[int]],
    max_len: int,
    max_samples_per_user: int | None = None,
) -> list[tuple[list[int], int, int]]:
    """Return samples of (sequence, positive_item, user_id)."""

    samples: list[tuple[list[int], int, int]] = []
    for user_id, seq in train_sequences.items():
        if len(seq) < 2:
            continue
        # next-item prediction samples
        start_t = 1
        if max_samples_per_user is not None:
            start_t = max(1, len(seq) - int(max_samples_per_user))
        for t in range(start_t, len(seq)):
            hist = seq[:t]
            pos = seq[t]
            samples.append((pad_left(hist, max_len), pos, user_id))
    return samples


def sample_negative(
    rng: np.random.Generator,
    num_items: int,
    seen: set[int],
) -> int:
    while True:
        j = int(rng.integers(1, num_items + 1))
        if j not in seen:
            return j


@torch.no_grad()
def recommend_sasrec(
    model: SASRec,
    history: list[int],
    seen: set[int],
    k: int,
    device: torch.device,
) -> list[int]:
    model.eval()
    seq = torch.tensor([pad_left(history, model.config.max_len)], dtype=torch.long, device=device)
    h = model.forward(seq)[:, -1, :]  # (1,D)
    item_emb = model.item_emb.weight[: model.num_items + 1]  # (num_items+1,D)
    if bool(model.config.normalize):
        h = F.normalize(h, dim=-1)
        item_emb = F.normalize(item_emb, dim=-1)
    t = float(getattr(model.config, "temperature", 1.0))
    if t <= 0:
        t = 1.0
    scores = ((item_emb @ h.squeeze(0)) / t).detach().cpu().numpy()
    scores[0] = -1e18
    for i in seen:
        if 0 <= i < len(scores):
            scores[i] = -1e18
    topk = np.argsort(-scores)[:k]
    return [int(x) for x in topk.tolist()]


def train_sasrec(
    model: SASRec,
    train_sequences: dict[int, list[int]],
    user_seen: dict[int, set[int]],
    config: SASRecConfig,
    device: torch.device,
) -> SASRec:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    rng = np.random.default_rng(config.seed)

    samples = generate_sasrec_samples(
        train_sequences,
        max_len=config.max_len,
        max_samples_per_user=config.max_samples_per_user,
    )
    if not samples:
        return model

    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    model.to(device)
    model.train()

    loss_kind = str(config.loss).lower().strip()
    if loss_kind not in {"bce", "bpr", "sampled_softmax"}:
        raise ValueError("SASRecConfig.loss must be one of: bce, bpr, sampled_softmax")

    for _epoch in range(config.epochs):
        rng.shuffle(samples)
        for start in range(0, len(samples), config.batch_size):
            batch = samples[start : start + config.batch_size]
            seqs = torch.tensor([s for s, _p, _u in batch], dtype=torch.long, device=device)
            pos = torch.tensor([p for _s, p, _u in batch], dtype=torch.long, device=device)
            uids = [u for _s, _p, u in batch]

            # multi-negative
            num_neg = max(1, int(config.num_neg))
            neg_items = []
            for u in uids:
                seen = user_seen.get(u, set())
                neg_items.append([sample_negative(rng, model.num_items, seen) for _ in range(num_neg)])
            neg = torch.tensor(neg_items, dtype=torch.long, device=device)  # (B, num_neg)

            if loss_kind == "bce":
                pos_scores = model.score_last(seqs, pos)  # (B,)
                neg_scores = model.score_last(seqs, neg)  # (B, num_neg)
                loss = bce(pos_scores, torch.ones_like(pos_scores)) + bce(
                    neg_scores, torch.zeros_like(neg_scores)
                )
            elif loss_kind == "bpr":
                pos_scores = model.score_last(seqs, pos).unsqueeze(-1)  # (B,1)
                neg_scores = model.score_last(seqs, neg)  # (B, num_neg)
                x = pos_scores - neg_scores
                loss = (-torch.log(torch.sigmoid(x) + 1e-8)).mean()
            else:  # sampled_softmax
                cand = torch.cat([pos.unsqueeze(-1), neg], dim=1)  # (B, 1+num_neg)
                scores = model.score_last(seqs, cand)  # (B, 1+num_neg)
                labels = torch.zeros((scores.size(0),), dtype=torch.long, device=device)
                loss = ce(scores, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

    return model


@torch.no_grad()
def score_candidates_sasrec(
    model: SASRec,
    history: list[int],
    candidates: list[int],
    device: torch.device,
) -> np.ndarray:
    """Score candidate items for next-item recommendation."""

    model.eval()
    if not candidates:
        return np.zeros((0,), dtype=np.float32)
    seq = torch.tensor([pad_left(history, model.config.max_len)], dtype=torch.long, device=device)
    items = torch.tensor([candidates], dtype=torch.long, device=device)  # (1,C)
    scores = model.score_last(seq, items)[0].detach().cpu().numpy()
    return scores.astype(np.float32)
