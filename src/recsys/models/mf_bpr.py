from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class BPRMFConfig:
    num_factors: int = 64
    learning_rate: float = 0.05
    reg: float = 1e-4
    epochs: int = 20
    steps_per_epoch: int = 200_000
    seed: int = 42


class BPRMF:
    """Two-tower dot-product retrieval model trained with BPR loss.

    This is a minimal candidate-generation implementation suitable for MovieLens 100K.
    """

    def __init__(self, num_users: int, num_items: int, config: BPRMFConfig):
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config

        rng = np.random.default_rng(config.seed)
        scale = 0.01
        self.user_factors = rng.normal(0.0, scale, size=(self.num_users + 1, config.num_factors)).astype(
            np.float32
        )
        self.item_factors = rng.normal(0.0, scale, size=(self.num_items + 1, config.num_factors)).astype(
            np.float32
        )

    def score_user_items(self, user_id: int) -> np.ndarray:
        u = self.user_factors[user_id]
        return self.item_factors @ u

    def fit(self, user_pos_items: dict[int, np.ndarray]) -> None:
        rng = np.random.default_rng(self.config.seed)
        users = np.array(sorted(user_pos_items.keys()), dtype=np.int32)

        for _epoch in range(self.config.epochs):
            for _step in range(self.config.steps_per_epoch):
                user_id = int(rng.choice(users))
                pos_items = user_pos_items[user_id]
                if len(pos_items) == 0:
                    continue

                pos_item = int(rng.choice(pos_items))

                # sample a negative item not in positives
                while True:
                    neg_item = int(rng.integers(1, self.num_items + 1))
                    if neg_item not in pos_items:
                        break

                u = self.user_factors[user_id]
                i = self.item_factors[pos_item]
                j = self.item_factors[neg_item]

                x_uij = float(u @ (i - j))
                g = float(sigmoid(-x_uij))  # d/dx of -log(sigmoid(x)) is -sigmoid(-x)

                lr = self.config.learning_rate
                reg = self.config.reg

                self.user_factors[user_id] += lr * (g * (i - j) - reg * u)
                self.item_factors[pos_item] += lr * (g * u - reg * i)
                self.item_factors[neg_item] += lr * (-g * u - reg * j)

    def recommend(
        self,
        user_id: int,
        k: int,
        exclude_items: set[int] | None = None,
    ) -> list[int]:
        scores = self.score_user_items(user_id)
        scores[0] = -np.inf  # item ids are 1-indexed
        if exclude_items:
            for item_id in exclude_items:
                if 0 <= item_id < len(scores):
                    scores[item_id] = -np.inf

        # For 1682 items, full sort is fine.
        topk = np.argsort(-scores)[:k]
        return [int(x) for x in topk.tolist()]

