"""Probabilistic matrix factorization trained on observed ratings only."""

from __future__ import annotations

import numpy as np
import pandas as pd


class PMFRecommender:
    """MAP-PMF with fixed baselines and Gaussian priors on latent factors."""

    def __init__(
        self,
        n_factors: int = 50,
        learning_rate: float = 0.01,
        regularization: float = 0.05,
        n_epochs: int = 30,
        init_scale: float = 0.1,
        random_state: int = 42,
    ) -> None:
        if n_factors < 1:
            raise ValueError("n_factors must be at least 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")

        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        self.init_scale = init_scale
        self.random_state = random_state
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.predictions: np.ndarray | None = None
        self.history: list[float] = []

    def fit(
        self,
        train: pd.DataFrame,
        user_index: dict[int, int],
        movie_index: dict[int, int],
        global_mean: float,
        user_bias: np.ndarray,
        item_bias: np.ndarray,
    ) -> "PMFRecommender":
        """Fit latent factors on the observed training ratings."""
        rows = train["user_id"].map(user_index).to_numpy(dtype=np.int32)
        columns = train["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
        if np.isnan(rows).any() or np.isnan(columns).any():
            raise ValueError("Training ratings contain IDs absent from the index maps")

        values = train["rating"].to_numpy(dtype=np.float32)
        n_users = len(user_index)
        n_items = len(movie_index)
        rng = np.random.default_rng(self.random_state)
        self.user_factors = rng.normal(
            0, self.init_scale, (n_users, self.n_factors)
        ).astype(np.float32)
        self.item_factors = rng.normal(
            0, self.init_scale, (n_items, self.n_factors)
        ).astype(np.float32)
        self.global_mean = float(global_mean)
        self.user_bias = np.asarray(user_bias, dtype=np.float32)
        self.item_bias = np.asarray(item_bias, dtype=np.float32)
        self.history = []

        for _ in range(self.n_epochs):
            predicted = (
                self.global_mean
                + self.user_bias[rows]
                + self.item_bias[columns]
                + np.einsum(
                    "ij,ij->i", self.user_factors[rows], self.item_factors[columns]
                )
            )
            error = values - predicted
            previous_user_factors = self.user_factors[rows].copy()

            user_grad = np.zeros_like(self.user_factors)
            item_grad = np.zeros_like(self.item_factors)
            np.add.at(
                user_grad, rows, -error[:, None] * self.item_factors[columns]
            )
            np.add.at(item_grad, columns, -error[:, None] * previous_user_factors)

            self.user_factors -= self.learning_rate * (
                user_grad + self.regularization * self.user_factors
            )
            self.item_factors -= self.learning_rate * (
                item_grad + self.regularization * self.item_factors
            )
            self.history.append(float(np.mean(error**2)))

        baseline = self.global_mean + self.user_bias[:, None] + self.item_bias[None, :]
        self.predictions = np.clip(
            baseline + self.user_factors @ self.item_factors.T, 1.0, 5.0
        ).astype(np.float32)
        return self

    def predict(self, user_index: int, item_index: int) -> float:
        """Return the predicted rating for one matrix coordinate."""
        if self.predictions is None:
            raise RuntimeError("Model must be fitted before predicting")
        return float(self.predictions[user_index, item_index])

    def predict_for_user(self, user_index: int) -> np.ndarray:
        """Return predicted ratings for a user across every movie."""
        if self.predictions is None:
            raise RuntimeError("Model must be fitted before predicting")
        return self.predictions[user_index]
