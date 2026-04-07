from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LightGCNConfig:
    dim: int = 64
    num_layers: int = 3
    lr: float = 1e-3
    reg: float = 1e-4
    batch_size: int = 4096
    epochs: int = 50
    steps_per_epoch: int | None = None
    seed: int = 42
    neg_pop_ratio: float = 0.0
    neg_pop_power: float = 0.75


class LightGCN(nn.Module):
    def __init__(self, num_users: int, num_items: int, norm_adj: torch.Tensor, config: LightGCNConfig):
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config
        self.norm_adj = norm_adj  # sparse COO (N,N), N=num_users+num_items+1 (1-indexed)

        scale = 0.01
        self.user_emb = nn.Embedding(self.num_users + 1, config.dim)
        self.item_emb = nn.Embedding(self.num_items + 1, config.dim)
        nn.init.normal_(self.user_emb.weight, std=scale)
        nn.init.normal_(self.item_emb.weight, std=scale)

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return final user/item embeddings (mean of layer outputs)."""

        ego_users = self.user_emb.weight  # (U+1,D)
        ego_items = self.item_emb.weight  # (I+1,D)
        ego = torch.cat([ego_users, ego_items], dim=0)  # (U+I+2,D); note: index alignment uses 0..U then U+1..U+I
        out = ego
        x = ego
        for _ in range(self.config.num_layers):
            x = torch.sparse.mm(self.norm_adj, x)
            out = out + x
        out = out / float(self.config.num_layers + 1)
        user_out = out[: self.num_users + 1]
        item_out = out[self.num_users + 1 :]
        return user_out, item_out

    def bpr_loss(self, users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        user_out, item_out = self.propagate()
        u = user_out[users]
        i = item_out[pos]
        j = item_out[neg]
        x_uij = (u * (i - j)).sum(dim=-1)
        loss = (-torch.log(torch.sigmoid(x_uij) + 1e-8)).mean()
        reg = self.config.reg * (u.norm(2).pow(2) + i.norm(2).pow(2) + j.norm(2).pow(2)) / users.shape[0]
        return loss + reg

    @torch.no_grad()
    def recommend(self, user_id: int, seen: set[int], k: int) -> list[int]:
        self.eval()
        user_out, item_out = self.propagate()
        u = user_out[user_id]  # (D,)
        scores = (item_out @ u).detach().cpu().numpy()
        scores[0] = -1e18
        for it in seen:
            if 0 <= it < len(scores):
                scores[it] = -1e18
        topk = np.argsort(-scores)[:k]
        return [int(x) for x in topk.tolist()]


def build_norm_adj(num_users: int, num_items: int, user_item_pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Build normalized adjacency for bipartite graph.

    Node indexing:
      - users: 1..U
      - items: U+1..U+I
    Total nodes: U+I (+0 unused)
    """

    u = int(num_users)
    i = int(num_items)
    n = u + i + 1

    rows = []
    cols = []
    for user_id, item_id in user_item_pairs:
        ui = int(user_id)
        vi = u + int(item_id)
        rows.extend([ui, vi])
        cols.extend([vi, ui])

    idx = torch.tensor([rows, cols], dtype=torch.long)
    vals = torch.ones((len(rows),), dtype=torch.float32)
    adj = torch.sparse_coo_tensor(idx, vals, size=(n + 1, n + 1)).coalesce()

    # D^{-1/2} A D^{-1/2}
    deg = torch.sparse.sum(adj, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
    r, c = adj.indices()
    v = adj.values() * deg_inv_sqrt[r] * deg_inv_sqrt[c]
    norm = torch.sparse_coo_tensor(adj.indices(), v, size=adj.size()).coalesce()
    return norm


def sample_bpr_batch(
    rng: np.random.Generator,
    user_pos: dict[int, list[int]],
    num_items: int,
    batch_size: int,
    pop_items: np.ndarray | None,
    pop_probs: np.ndarray | None,
    neg_pop_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = rng.choice(np.array(list(user_pos.keys()), dtype=np.int32), size=batch_size, replace=True)
    pos = np.zeros((batch_size,), dtype=np.int32)
    neg = np.zeros((batch_size,), dtype=np.int32)
    for idx, u in enumerate(users):
        pos_items = user_pos[int(u)]
        p = int(rng.choice(pos_items))
        pos[idx] = p
        seen = set(pos_items)
        while True:
            if pop_items is not None and pop_probs is not None and float(rng.random()) < float(neg_pop_ratio):
                j = int(rng.choice(pop_items, p=pop_probs))
            else:
                j = int(rng.integers(1, num_items + 1))
            if j not in seen:
                neg[idx] = j
                break
    return users, pos, neg


def train_lightgcn(
    model: LightGCN,
    user_pos: dict[int, list[int]],
    num_items: int,
    config: LightGCNConfig,
    device: torch.device,
) -> LightGCN:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    model.train()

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
        steps_per_epoch = max(1, int(sum(len(v) for v in user_pos.values()) / config.batch_size))
    else:
        steps_per_epoch = int(config.steps_per_epoch)

    for _epoch in range(config.epochs):
        for _ in range(steps_per_epoch):
            u, p, n = sample_bpr_batch(
                rng,
                user_pos,
                num_items=num_items,
                batch_size=config.batch_size,
                pop_items=pop_items,
                pop_probs=pop_probs,
                neg_pop_ratio=float(config.neg_pop_ratio),
            )
            users = torch.tensor(u, dtype=torch.long, device=device)
            pos = torch.tensor(p, dtype=torch.long, device=device)
            neg = torch.tensor(n, dtype=torch.long, device=device)
            loss = model.bpr_loss(users, pos, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model
