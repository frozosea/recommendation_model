from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class NeuMFConfig:
    gmf_dim: int = 32
    mlp_dim: int = 64
    mlp_layers: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    reg: float = 1e-4
    batch_size: int = 4096
    epochs: int = 20
    steps_per_epoch: int | None = None
    seed: int = 42
    num_neg: int = 4
    # negative sampling
    neg_pop_ratio: float = 0.0  # 0=uniform only, 1=pop only
    neg_pop_power: float = 0.75
    neg_hard_ratio: float = 0.0  # 0=disable hard negatives


class NeuMF(nn.Module):
    def __init__(self, num_users: int, num_items: int, config: NeuMFConfig):
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config

        self.global_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.user_bias = nn.Embedding(self.num_users + 1, 1)
        self.item_bias = nn.Embedding(self.num_items + 1, 1)

        self.gmf_user = nn.Embedding(self.num_users + 1, config.gmf_dim)
        self.gmf_item = nn.Embedding(self.num_items + 1, config.gmf_dim)

        self.mlp_user = nn.Embedding(self.num_users + 1, config.mlp_dim)
        self.mlp_item = nn.Embedding(self.num_items + 1, config.mlp_dim)

        layers = []
        dim = config.mlp_dim * 2
        for _ in range(config.mlp_layers):
            layers.append(nn.Linear(dim, config.mlp_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(config.dropout))
            dim = config.mlp_dim
        self.mlp = nn.Sequential(*layers)

        self.out = nn.Linear(config.gmf_dim + config.mlp_dim, 1)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.normal_(self.gmf_user.weight, std=0.01)
        nn.init.normal_(self.gmf_item.weight, std=0.01)
        nn.init.normal_(self.mlp_user.weight, std=0.01)
        nn.init.normal_(self.mlp_item.weight, std=0.01)

    def forward(self, user_id: torch.Tensor, item_id: torch.Tensor) -> torch.Tensor:
        b = self.global_bias + self.user_bias(user_id).squeeze(-1) + self.item_bias(item_id).squeeze(-1)
        gmf = self.gmf_user(user_id) * self.gmf_item(item_id)
        mlp_in = torch.cat([self.mlp_user(user_id), self.mlp_item(item_id)], dim=-1)
        mlp = self.mlp(mlp_in)
        x = torch.cat([gmf, mlp], dim=-1)
        return self.out(x).squeeze(-1) + b

    @torch.no_grad()
    def recommend(self, user_id: int, seen: set[int], k: int, device: torch.device) -> list[int]:
        self.eval()
        u = torch.full((self.num_items + 1,), user_id, dtype=torch.long, device=device)
        items = torch.arange(0, self.num_items + 1, dtype=torch.long, device=device)
        logits = self.forward(u, items).detach().cpu().numpy()
        logits[0] = -1e18
        for it in seen:
            if 0 <= it < len(logits):
                logits[it] = -1e18
        topk = np.argsort(-logits)[:k]
        return [int(x) for x in topk.tolist()]


def sample_train_pairs(
    rng: np.random.Generator,
    user_pos: dict[int, list[int]],
    user_seen: dict[int, set[int]] | None,
    num_items: int,
    batch_size: int,
    num_neg: int,
    pop_items: np.ndarray | None,
    pop_probs: np.ndarray | None,
    neg_pop_ratio: float,
    hard_negs_by_user: dict[int, list[int]] | None,
    neg_hard_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = rng.choice(np.array(list(user_pos.keys()), dtype=np.int32), size=batch_size, replace=True)
    pos_items = np.zeros((batch_size,), dtype=np.int32)
    for idx, u in enumerate(users):
        pos_items[idx] = int(rng.choice(user_pos[int(u)]))

    # expand with negatives
    u_out = np.repeat(users, 1 + num_neg)
    i_out = np.zeros((batch_size * (1 + num_neg),), dtype=np.int32)
    y_out = np.zeros((batch_size * (1 + num_neg),), dtype=np.float32)

    for b in range(batch_size):
        u = int(users[b])
        seen = user_seen.get(u, set()) if user_seen is not None else set(user_pos[u])
        i_out[b * (1 + num_neg)] = int(pos_items[b])
        y_out[b * (1 + num_neg)] = 1.0
        for j in range(num_neg):
            # try hard -> pop -> uniform, with fallbacks
            for _attempt in range(50):
                r = float(rng.random())
                it = None
                if (
                    hard_negs_by_user is not None
                    and float(neg_hard_ratio) > 0.0
                    and r < float(neg_hard_ratio)
                    and (cand := hard_negs_by_user.get(u)) is not None
                    and len(cand) > 0
                ):
                    it = int(rng.choice(np.asarray(cand, dtype=np.int32)))
                elif pop_items is not None and pop_probs is not None and float(rng.random()) < float(neg_pop_ratio):
                    it = int(rng.choice(pop_items, p=pop_probs))
                else:
                    it = int(rng.integers(1, num_items + 1))

                if it not in seen:
                    i_out[b * (1 + num_neg) + 1 + j] = int(it)
                    break
            else:
                # very unlikely; final uniform fallback
                while True:
                    it = int(rng.integers(1, num_items + 1))
                    if it not in seen:
                        i_out[b * (1 + num_neg) + 1 + j] = int(it)
                        break

    return u_out, i_out, y_out


def train_neumf(
    model: NeuMF,
    user_pos: dict[int, list[int]],
    num_items: int,
    config: NeuMFConfig,
    device: torch.device,
    *,
    user_seen: dict[int, set[int]] | None = None,
    hard_negs_by_user: dict[int, list[int]] | None = None,
) -> NeuMF:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.reg)
    bce = nn.BCEWithLogitsLoss()

    # popularity distribution for negative sampling (optional)
    pop_items = None
    pop_probs = None
    if config.neg_pop_ratio > 0:
        counts = np.zeros((num_items + 1,), dtype=np.float64)
        for items in user_pos.values():
            for it in items:
                counts[int(it)] += 1.0
        items = np.arange(1, num_items + 1, dtype=np.int32)
        probs = (counts[1:] + 1.0) ** float(config.neg_pop_power)
        probs = probs / probs.sum()
        pop_items = items
        pop_probs = probs.astype(np.float64)

    if config.steps_per_epoch is None:
        num_pos = sum(len(v) for v in user_pos.values())
        steps_per_epoch = max(1, int(num_pos / max(1, config.batch_size)))
    else:
        steps_per_epoch = int(config.steps_per_epoch)

    for _epoch in range(config.epochs):
        for _ in range(steps_per_epoch):
            u, i, y = sample_train_pairs(
                rng,
                user_pos,
                user_seen,
                num_items=num_items,
                batch_size=config.batch_size,
                num_neg=config.num_neg,
                pop_items=pop_items,
                pop_probs=pop_probs,
                neg_pop_ratio=float(config.neg_pop_ratio),
                hard_negs_by_user=hard_negs_by_user,
                neg_hard_ratio=float(config.neg_hard_ratio),
            )
            uu = torch.tensor(u, dtype=torch.long, device=device)
            ii = torch.tensor(i, dtype=torch.long, device=device)
            yy = torch.tensor(y, dtype=torch.float32, device=device)
            logits = model(uu, ii)
            loss = bce(logits, yy)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model
