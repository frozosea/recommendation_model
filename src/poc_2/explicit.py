from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExplicitMFConfig:
    num_factors: int = 64
    learning_rate: float = 0.01
    reg: float = 1e-3
    epochs: int = 20
    seed: int = 42
    shuffle: bool = True


class ExplicitMF:
    """Explicit matrix factorization with biases trained with SGD on MSE."""

    def __init__(self, num_users: int, num_items: int, config: ExplicitMFConfig):
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config

        rng = np.random.default_rng(config.seed)
        scale = 0.01
        self.global_bias = 0.0
        self.user_bias = np.zeros((self.num_users + 1,), dtype=np.float32)
        self.item_bias = np.zeros((self.num_items + 1,), dtype=np.float32)
        self.user_factors = rng.normal(0.0, scale, size=(self.num_users + 1, config.num_factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, scale, size=(self.num_items + 1, config.num_factors)).astype(np.float32)

    def predict(self, user_id: int, item_id: int) -> float:
        return float(
            self.global_bias
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + (self.user_factors[user_id] @ self.item_factors[item_id])
        )

    def fit(self, train: pd.DataFrame) -> None:
        required = {"user_id", "item_id", "rating"}
        missing = required - set(train.columns)
        if missing:
            raise ValueError(f"train missing columns: {sorted(missing)}")

        rng = np.random.default_rng(self.config.seed)
        rows = train[["user_id", "item_id", "rating"]].to_numpy(dtype=np.float32)

        for _epoch in range(self.config.epochs):
            if self.config.shuffle:
                rng.shuffle(rows)

            for u_f, i_f, r in rows:
                u = int(u_f)
                i = int(i_f)
                r_ui = float(r)

                pred = self.predict(u, i)
                err = r_ui - pred

                lr = self.config.learning_rate
                reg = self.config.reg

                self.global_bias += lr * (err - reg * self.global_bias)
                self.user_bias[u] += lr * (err - reg * self.user_bias[u])
                self.item_bias[i] += lr * (err - reg * self.item_bias[i])

                pu = self.user_factors[u]
                qi = self.item_factors[i]

                self.user_factors[u] += lr * (err * qi - reg * pu)
                self.item_factors[i] += lr * (err * pu - reg * qi)

    def rmse(self, test: pd.DataFrame) -> float:
        se = 0.0
        n = 0
        for u, i, r in test[["user_id", "item_id", "rating"]].itertuples(index=False):
            pred = self.predict(int(u), int(i))
            err = float(r) - pred
            se += err * err
            n += 1
        return float(np.sqrt(se / max(1, n)))

