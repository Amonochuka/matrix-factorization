"""Low-rank SVD recommender built with scipy's sparse SVD solver."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


class SVDRecommender:
    """Factorize bias-centered residuals and reconstruct full rating predictions."""

    def __init__(self, n_factors: int = 50, random_state: int = 42) -> None:
        if n_factors < 1:
            raise ValueError("n_factors must be at least 1")
        self.n_factors = n_factors
        self.random_state = random_state
        self.predictions: np.ndarray | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.singular_values: np.ndarray | None = None

    def fit(
        self,
        normalized_matrix: np.ndarray,
        global_mean: float,
        user_bias: np.ndarray,
        item_bias: np.ndarray,
    ) -> "SVDRecommender":
        """Run truncated SVD on the observed centered ratings and store predictions."""
        matrix = np.nan_to_num(normalized_matrix, nan=0.0).astype(np.float32, copy=False)
        u, singular_values, vt = svds(
            csr_matrix(matrix), k=self.n_factors, random_state=self.random_state
        )
        order = np.argsort(singular_values)[::-1]
        self.singular_values = singular_values[order]
        self.user_factors = (u[:, order] * self.singular_values).astype(np.float32)
        self.item_factors = vt[order, :].T.astype(np.float32)

        baseline = global_mean + user_bias[:, None] + item_bias[None, :]
        reconstructed = self.user_factors @ self.item_factors.T
        self.predictions = np.clip(baseline + reconstructed, 1.0, 5.0).astype(np.float32)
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
