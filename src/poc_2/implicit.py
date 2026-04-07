from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass(frozen=True)
class ImplicitTwoTowerConfig:
    num_factors: int = 64
    learning_rate: float = 0.05
    reg: float = 1e-4
    epochs: int = 10
    steps_per_epoch: int = 100_000
    seed: int = 42
    # negative sampling mix
    neg_uniform_ratio: float = 0.6
    neg_pop_ratio: float = 0.3
    neg_hard_ratio: float = 0.1
    hard_pool_size: int = 200
    # content tower
    use_genre_content: bool = True
    genre_dim: int = 16
    # "right now" user encoder (inference-time): blend learned user embedding with time-decayed history
    use_history_user_encoder: bool = True
    history_alpha: float = 0.5
    history_half_life_days: float = 30.0
    history_last_n: int = 50


class ImplicitTwoTower:
    """Two-tower candidate model for implicit 'like' interactions.

    - dot-product retrieval
    - global/user/item bias terms
    - negative sampling: uniform + popularity-weighted + hard negatives
    - optional genre-content term in item representation
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_genres: int,
        item_genres: dict[int, np.ndarray],
        item_popularity: dict[int, int],
        config: ImplicitTwoTowerConfig,
    ):
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.num_genres = int(num_genres)
        self.item_genres = item_genres
        self.item_popularity = item_popularity
        self.config = config

        rng = np.random.default_rng(config.seed)
        scale = 0.01

        self.global_bias = 0.0
        self.user_bias = np.zeros((self.num_users + 1,), dtype=np.float32)
        self.item_bias = np.zeros((self.num_items + 1,), dtype=np.float32)

        self.user_factors = rng.normal(0.0, scale, size=(self.num_users + 1, config.num_factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, scale, size=(self.num_items + 1, config.num_factors)).astype(np.float32)

        self.genre_factors = rng.normal(0.0, scale, size=(self.num_genres, config.genre_dim)).astype(np.float32)
        self.genre_proj = rng.normal(0.0, scale, size=(config.genre_dim, config.num_factors)).astype(np.float32)

        self._pop_items, self._pop_probs = self._build_pop_distribution()
        self._item_vec_cache: np.ndarray | None = None

    def _build_pop_distribution(self) -> tuple[np.ndarray, np.ndarray]:
        items = np.arange(1, self.num_items + 1, dtype=np.int32)
        counts = np.array([self.item_popularity.get(int(i), 0) for i in items], dtype=np.float64)
        # smooth to avoid zeros
        probs = (counts + 1.0) ** 0.75
        probs = probs / probs.sum()
        return items, probs.astype(np.float64)

    def _item_vector(self, item_id: int) -> np.ndarray:
        v = self.item_factors[item_id]
        if not self.config.use_genre_content:
            return v

        g = self.item_genres.get(item_id)
        if g is None:
            return v

        genre_ids = np.where(g > 0)[0]
        if len(genre_ids) == 0:
            return v

        content = self.genre_factors[genre_ids].mean(axis=0)  # (genre_dim,)
        content_proj = content @ self.genre_proj  # (num_factors,)
        return v + content_proj.astype(np.float32)

    def prepare_inference_cache(self) -> None:
        """Precompute item vectors (including genre content) for fast inference."""

        mat = self.item_factors.copy().astype(np.float32)
        if self.config.use_genre_content:
            for item_id in range(1, self.num_items + 1):
                g = self.item_genres.get(item_id)
                if g is None:
                    continue
                genre_ids = np.where(g > 0)[0]
                if len(genre_ids) == 0:
                    continue
                content = self.genre_factors[genre_ids].mean(axis=0)
                content_proj = content @ self.genre_proj
                mat[item_id] = (mat[item_id] + content_proj.astype(np.float32)).astype(np.float32)
        self._item_vec_cache = mat

    def score(self, user_id: int, item_id: int) -> float:
        u = self.user_factors[user_id]
        v = self._item_vector(item_id)
        return float(self.global_bias + self.user_bias[user_id] + self.item_bias[item_id] + (u @ v))

    def user_vector_from_history(
        self,
        user_id: int,
        liked_history: list[tuple[int, int]],
        now_ts: int,
    ) -> np.ndarray:
        """Time-decayed average of last-N liked item vectors, blended with learned user embedding."""

        u_base = self.user_factors[user_id]
        if not self.config.use_history_user_encoder:
            return u_base
        if not liked_history:
            return u_base

        take = liked_history[-self.config.history_last_n :] if self.config.history_last_n > 0 else liked_history
        half_life_seconds = max(1.0, float(self.config.history_half_life_days) * 86400.0)

        weights = []
        vecs = []
        for item_id, ts in take:
            age = max(0.0, float(now_ts - ts))
            w = 0.5 ** (age / half_life_seconds)
            weights.append(w)
            vecs.append(self._item_vector(int(item_id)))

        if not vecs:
            return u_base

        w = np.asarray(weights, dtype=np.float32)
        mat = np.stack(vecs, axis=0).astype(np.float32)
        u_hist = (w[:, None] * mat).sum(axis=0) / max(1e-6, float(w.sum()))

        a = float(np.clip(self.config.history_alpha, 0.0, 1.0))
        return ((1.0 - a) * u_base + a * u_hist).astype(np.float32)

    def score_now(
        self,
        user_id: int,
        item_id: int,
        liked_history: list[tuple[int, int]],
        now_ts: int,
    ) -> float:
        u = self.user_vector_from_history(user_id, liked_history, now_ts)
        v = self._item_vector(item_id)
        return float(self.global_bias + self.user_bias[user_id] + self.item_bias[item_id] + (u @ v))

    def recommend_now(
        self,
        user_id: int,
        k: int,
        liked_history: list[tuple[int, int]],
        now_ts: int,
        exclude_items: set[int] | None = None,
    ) -> list[int]:
        u = self.user_vector_from_history(user_id, liked_history, now_ts)
        if self._item_vec_cache is None:
            self.prepare_inference_cache()
        scores = self._item_vec_cache @ u
        scores = scores.astype(np.float32)
        scores += self.global_bias + self.user_bias[user_id] + self.item_bias

        scores[0] = -np.inf
        if exclude_items:
            for i in exclude_items:
                if 0 <= i < len(scores):
                    scores[i] = -np.inf

        topk = np.argsort(-scores)[:k]
        return [int(x) for x in topk.tolist()]

    def recommend(
        self,
        user_id: int,
        k: int,
        exclude_items: set[int] | None = None,
        include_content: bool = False,
    ) -> list[int]:
        u = self.user_factors[user_id]
        if include_content:
            if self._item_vec_cache is None:
                self.prepare_inference_cache()
            item_mat = self._item_vec_cache
        else:
            item_mat = self.item_factors
        scores = item_mat @ u
        scores = scores.astype(np.float32)
        scores += self.global_bias + self.user_bias[user_id] + self.item_bias

        scores[0] = -np.inf
        if exclude_items:
            for i in exclude_items:
                if 0 <= i < len(scores):
                    scores[i] = -np.inf

        topk = np.argsort(-scores)[:k]
        return [int(x) for x in topk.tolist()]

    def _sample_negative(self, rng: np.random.Generator, user_id: int, user_pos_set: set[int]) -> int:
        r = float(rng.random())
        if r < self.config.neg_uniform_ratio:
            while True:
                j = int(rng.integers(1, self.num_items + 1))
                if j not in user_pos_set:
                    return j
        if r < self.config.neg_uniform_ratio + self.config.neg_pop_ratio:
            while True:
                j = int(rng.choice(self._pop_items, p=self._pop_probs))
                if j not in user_pos_set:
                    return j

        # hard negatives: sample from top scored items excluding positives
        pool_k = max(10, self.config.hard_pool_size)
        pool = self.recommend(user_id, k=pool_k, exclude_items=user_pos_set, include_content=False)
        if not pool:
            # fallback
            return self._sample_negative(rng, user_id, user_pos_set)
        return int(rng.choice(np.asarray(pool, dtype=np.int32)))

    def fit(self, user_pos_items: dict[int, np.ndarray]) -> None:
        self._item_vec_cache = None
        rng = np.random.default_rng(self.config.seed)
        users = np.array(sorted(user_pos_items.keys()), dtype=np.int32)
        user_pos_sets: dict[int, set[int]] = {u: set(int(x) for x in items.tolist()) for u, items in user_pos_items.items()}

        # normalize ratios
        s = self.config.neg_uniform_ratio + self.config.neg_pop_ratio + self.config.neg_hard_ratio
        if s <= 0:
            raise ValueError("negative sampling ratios must sum to > 0")

        for _epoch in range(self.config.epochs):
            for _step in range(self.config.steps_per_epoch):
                user_id = int(rng.choice(users))
                pos_items = user_pos_items[user_id]
                if len(pos_items) == 0:
                    continue
                pos_item = int(rng.choice(pos_items))

                pos_set = user_pos_sets[user_id]
                neg_item = self._sample_negative(rng, user_id, pos_set)

                u = self.user_factors[user_id]
                i_vec = self._item_vector(pos_item)
                j_vec = self._item_vector(neg_item)

                x_ui = float(self.global_bias + self.user_bias[user_id] + self.item_bias[pos_item] + (u @ i_vec))
                x_uj = float(self.global_bias + self.user_bias[user_id] + self.item_bias[neg_item] + (u @ j_vec))
                x_uij = x_ui - x_uj

                g = sigmoid(-x_uij)  # gradient scalar

                lr = self.config.learning_rate
                reg = self.config.reg

                # biases
                self.user_bias[user_id] += lr * (g - reg * self.user_bias[user_id])
                self.item_bias[pos_item] += lr * (g - reg * self.item_bias[pos_item])
                self.item_bias[neg_item] += lr * (-g - reg * self.item_bias[neg_item])

                # factors
                self.user_factors[user_id] += lr * (g * (i_vec - j_vec) - reg * u)
                self.item_factors[pos_item] += lr * (g * u - reg * self.item_factors[pos_item])
                self.item_factors[neg_item] += lr * (-g * u - reg * self.item_factors[neg_item])

                # genre params (simple: only update when content is used and item has genres)
                if self.config.use_genre_content:
                    for item_id, sign in ((pos_item, +1.0), (neg_item, -1.0)):
                        gvec = self.item_genres.get(item_id)
                        if gvec is None:
                            continue
                        genre_ids = np.where(gvec > 0)[0]
                        if len(genre_ids) == 0:
                            continue
                        # d loss / d content_proj = -sign*g*u  (because score uses + u@content_proj)
                        grad_content_proj = (-(sign * g) * u).astype(np.float32)
                        content = self.genre_factors[genre_ids].mean(axis=0)  # (genre_dim,)
                        # update projection
                        self.genre_proj += lr * (np.outer(content, grad_content_proj) - reg * self.genre_proj)
                        # update genre embeddings (spread evenly)
                        grad_content = (grad_content_proj @ self.genre_proj.T).astype(np.float32)
                        self.genre_factors[genre_ids] += lr * ((grad_content / len(genre_ids)) - reg * self.genre_factors[genre_ids])

        self.prepare_inference_cache()
