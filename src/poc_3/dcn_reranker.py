from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class DCNRerankerConfig:
    user_emb_dim: int = 16
    item_emb_dim: int = 16
    genre_dim: int = 16
    num_cross_layers: int = 2
    deep_hidden: int = 64
    deep_layers: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 1024
    epochs: int = 10
    seed: int = 42


class CrossLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Linear(dim, 1, bias=True)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x_{l+1} = x0 * w(x_l) + x_l
        # w(x_l) -> (B,1)
        return x0 * self.w(x) + x


class DCNReranker(nn.Module):
    """PoC DCN-like reranker (CrossNet + MLP) for candidate re-ranking."""

    def __init__(self, num_users: int, num_items: int, num_genres: int, config: DCNRerankerConfig):
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.num_genres = int(num_genres)
        self.config = config

        self.user_emb = nn.Embedding(self.num_users + 1, config.user_emb_dim)
        self.item_emb = nn.Embedding(self.num_items + 1, config.item_emb_dim)
        self.genre_proj = nn.Linear(num_genres, config.genre_dim, bias=False)

        input_dim = config.user_emb_dim + config.item_emb_dim + config.genre_dim + 7  # 7 numeric features
        self.cross = nn.ModuleList([CrossLayer(input_dim) for _ in range(config.num_cross_layers)])

        deep_layers = []
        d = input_dim
        for _ in range(config.deep_layers):
            deep_layers.append(nn.Linear(d, config.deep_hidden))
            deep_layers.append(nn.ReLU())
            deep_layers.append(nn.Dropout(config.dropout))
            d = config.deep_hidden
        self.deep = nn.Sequential(*deep_layers)

        self.out = nn.Linear(input_dim + config.deep_hidden, 1)

    def forward(
        self,
        user_id: torch.Tensor,
        item_id: torch.Tensor,
        item_genres: torch.Tensor,
        numeric_feats: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_emb(user_id)
        v = self.item_emb(item_id)
        g = self.genre_proj(item_genres.float())
        x0 = torch.cat([u, v, g, numeric_feats.float()], dim=-1)

        x = x0
        for layer in self.cross:
            x = layer(x0, x)

        d = self.deep(x0)
        h = torch.cat([x, d], dim=-1)
        return self.out(h).squeeze(-1)


def train_dcn_reranker(
    model: DCNReranker,
    train_rows: list[tuple[int, int, np.ndarray, np.ndarray, int]],
    config: DCNRerankerConfig,
    device: torch.device,
) -> DCNReranker:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    bce = nn.BCEWithLogitsLoss()

    for _epoch in range(config.epochs):
        rng.shuffle(train_rows)
        for start in range(0, len(train_rows), config.batch_size):
            batch = train_rows[start : start + config.batch_size]
            u = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
            i = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
            g = torch.tensor(np.stack([x[2] for x in batch], axis=0), dtype=torch.float32, device=device)
            f = torch.tensor(np.stack([x[3] for x in batch], axis=0), dtype=torch.float32, device=device)
            y = torch.tensor([x[4] for x in batch], dtype=torch.float32, device=device)

            logits = model(u, i, g, f)
            loss = bce(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model

