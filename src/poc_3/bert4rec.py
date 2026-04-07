from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class BERT4RecConfig:
    max_len: int = 50
    dim: int = 64
    num_heads: int = 2
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 10
    seed: int = 42
    mask_prob: float = 0.15
    variants_per_user: int = 1
    tie_weights: bool = False
    # training mode:
    # - "mlm": classic masked-item modeling inside sequence
    # - "next": next-item modeling by appending [MASK] at end (matches recommend_bert4rec)
    # - "mixed": both (loss = mlm + next)
    mode: str = "mixed"
    max_samples_per_user: int | None = None


class BERT4Rec(nn.Module):
    def __init__(self, num_items: int, config: BERT4RecConfig):
        super().__init__()
        self.num_items = int(num_items)
        self.config = config
        self.pad_id = 0
        self.mask_id = self.num_items + 1

        self.item_emb = nn.Embedding(self.num_items + 2, config.dim, padding_idx=self.pad_id)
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
        self.out = None
        self.out_bias = None
        if bool(config.tie_weights):
            # weight tying: output projection uses item embedding matrix
            self.out_bias = nn.Parameter(torch.zeros((self.num_items + 2,), dtype=torch.float32))
        else:
            self.out = nn.Linear(config.dim, self.num_items + 2)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        device = seq.device
        bsz, seqlen = seq.shape
        pos = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.dropout(self.layer_norm(x))
        key_padding_mask = seq.eq(self.pad_id)
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        if self.out is not None:
            logits = self.out(h)
        else:
            # (B,L,D) @ (D,V) -> (B,L,V)
            logits = h @ self.item_emb.weight.t()
            logits = logits + self.out_bias
        return logits  # (B,L,V)


def pad_left(seq: list[int], max_len: int) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


def mask_sequence(
    rng: np.random.Generator,
    seq: list[int],
    num_items: int,
    mask_id: int,
    pad_id: int,
    mask_prob: float,
) -> tuple[list[int], list[int]]:
    """Return (masked_seq, labels) where labels are original item ids at masked positions, else -100."""

    masked = []
    labels = []
    for item in seq:
        if item == pad_id:
            masked.append(pad_id)
            labels.append(-100)
            continue
        if rng.random() < mask_prob:
            # BERT-style: 80% [MASK], 10% random item, 10% keep
            r = float(rng.random())
            if r < 0.8:
                masked.append(mask_id)
            elif r < 0.9:
                masked.append(int(rng.integers(1, int(num_items) + 1)))
            else:
                masked.append(item)
            labels.append(item)
        else:
            masked.append(item)
            labels.append(-100)
    # ensure at least 1 masked token in non-empty sequences
    if all(l == -100 for l in labels) and any(x != pad_id for x in seq):
        idxs = [i for i, x in enumerate(seq) if x != pad_id]
        pick = int(rng.choice(np.asarray(idxs, dtype=np.int32)))
        masked[pick] = mask_id
        labels[pick] = seq[pick]
    return masked, labels


def build_mlm_batches(
    train_sequences: dict[int, list[int]],
    max_len: int,
    mask_id: int,
    pad_id: int,
    mask_prob: float,
    variants_per_user: int,
    seed: int,
    num_items: int,
) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    batches: list[tuple[list[int], list[int]]] = []
    for seq in train_sequences.values():
        if len(seq) < 2:
            continue
        padded = pad_left(seq, max_len=max_len)
        for _ in range(max(1, int(variants_per_user))):
            masked, labels = mask_sequence(
                rng,
                padded,
                num_items=num_items,
                mask_id=mask_id,
                pad_id=pad_id,
                mask_prob=mask_prob,
            )
            batches.append((masked, labels))
    return batches


def build_next_item_batches(
    train_sequences: dict[int, list[int]],
    max_len: int,
    mask_id: int,
    pad_id: int,
    max_samples_per_user: int | None,
) -> list[tuple[list[int], list[int]]]:
    """Create next-item prediction examples that match inference.

    For each user sequence [i1, i2, ..., in] we create samples:
      input:  pad_left([i1..i_{t-1}], max_len-1) + [MASK]
      label:  [-100]*(max_len-1) + [i_t]
    """

    batches: list[tuple[list[int], list[int]]] = []
    for seq in train_sequences.values():
        if len(seq) < 2:
            continue

        start_t = 1
        if max_samples_per_user is not None:
            start_t = max(1, len(seq) - int(max_samples_per_user))

        for t in range(start_t, len(seq)):
            hist = seq[:t]
            target = int(seq[t])
            x = pad_left(hist, max_len=max_len - 1) + [mask_id]
            y = [-100] * (max_len - 1) + [target]
            # pad_id should never be supervised
            if target == pad_id:
                continue
            batches.append((x, y))
    return batches


def train_bert4rec(model: BERT4Rec, train_sequences: dict[int, list[int]], config: BERT4RecConfig, device: torch.device) -> BERT4Rec:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    rng = np.random.default_rng(config.seed)

    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    model.to(device)
    model.train()

    mode = str(config.mode).lower().strip()
    if mode not in {"mlm", "next", "mixed"}:
        raise ValueError("BERT4RecConfig.mode must be one of: mlm, next, mixed")

    for _epoch in range(config.epochs):
        examples: list[tuple[list[int], list[int]]] = []
        if mode in {"mlm", "mixed"}:
            examples.extend(
                build_mlm_batches(
                    train_sequences,
                    max_len=config.max_len,
                    mask_id=model.mask_id,
                    pad_id=model.pad_id,
                    mask_prob=config.mask_prob,
                    variants_per_user=config.variants_per_user,
                    seed=int(config.seed + _epoch),
                    num_items=model.num_items,
                )
            )
        if mode in {"next", "mixed"}:
            examples.extend(
                build_next_item_batches(
                    train_sequences,
                    max_len=config.max_len,
                    mask_id=model.mask_id,
                    pad_id=model.pad_id,
                    max_samples_per_user=config.max_samples_per_user,
                )
            )
        if not examples:
            return model
        rng.shuffle(examples)
        for start in range(0, len(examples), config.batch_size):
            batch = examples[start : start + config.batch_size]
            x = torch.tensor([m for m, _l in batch], dtype=torch.long, device=device)
            y = torch.tensor([l for _m, l in batch], dtype=torch.long, device=device)

            logits = model(x)  # (B,L,V)
            loss = ce(logits.view(-1, logits.size(-1)), y.view(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model


@torch.no_grad()
def recommend_bert4rec(
    model: BERT4Rec,
    history: list[int],
    seen: set[int],
    k: int,
    device: torch.device,
) -> list[int]:
    model.eval()
    # Put [MASK] at last position to predict next-item.
    seq = pad_left(history, max_len=model.config.max_len - 1) + [model.mask_id]
    x = torch.tensor([seq], dtype=torch.long, device=device)
    logits = model(x)[0, -1, :].detach().cpu().numpy()
    logits[model.pad_id] = -1e18
    logits[model.mask_id] = -1e18
    for it in seen:
        if 0 <= it < len(logits):
            logits[it] = -1e18
    topk = np.argsort(-logits)[:k]
    return [int(x) for x in topk.tolist()]


@torch.no_grad()
def score_candidates_bert4rec(
    model: BERT4Rec,
    history: list[int],
    candidates: list[int],
    device: torch.device,
) -> np.ndarray:
    """Score candidate items for next-item recommendation (logits at last position)."""

    model.eval()
    if not candidates:
        return np.zeros((0,), dtype=np.float32)
    seq = pad_left(history, max_len=model.config.max_len - 1) + [model.mask_id]
    x = torch.tensor([seq], dtype=torch.long, device=device)
    logits = model(x)[0, -1, :]
    idx = torch.tensor(candidates, dtype=torch.long, device=device)
    out = logits.index_select(0, idx).detach().cpu().numpy()
    return out.astype(np.float32)
