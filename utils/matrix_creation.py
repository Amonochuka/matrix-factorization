"""Build and normalize the sparse user-item interaction matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.data_loader import load_movielens_1m


@dataclass
class PreparedData:
    """Everything the models and dashboard need after preprocessing."""

    ratings: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    users: pd.DataFrame
    movies: pd.DataFrame
    normalized_matrix: np.ndarray
    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_index: dict[int, int]
    movie_index: dict[int, int]
    global_mean: float
    user_bias: np.ndarray
    item_bias: np.ndarray


def split_ratings(
    ratings: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split individual ratings so no test cell leaks into training."""
    return train_test_split(
        ratings, test_size=test_size, random_state=random_state, shuffle=True
    )


def build_index_maps(
    ratings: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, int]]:
    """Map raw MovieLens IDs to contiguous matrix row and column indices."""
    user_ids = np.sort(ratings["user_id"].unique())
    movie_ids = np.sort(ratings["movie_id"].unique())
    user_index = {int(raw): position for position, raw in enumerate(user_ids)}
    movie_index = {int(raw): position for position, raw in enumerate(movie_ids)}
    return user_ids, movie_ids, user_index, movie_index


def row_column_indices(
    ratings: pd.DataFrame,
    user_index: dict[int, int],
    movie_index: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Translate rating IDs into matrix coordinates."""
    rows = ratings["user_id"].map(user_index).to_numpy(dtype=np.int32)
    columns = ratings["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
    if np.isnan(rows).any() or np.isnan(columns).any():
        raise ValueError("Ratings contain IDs that are absent from the index maps")
    return rows, columns


def compute_baselines(
    train: pd.DataFrame,
    user_index: dict[int, int],
    movie_index: dict[int, int],
    shrinkage: float = 10.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate global, user, and item biases with shrinkage for sparse users."""
    rows, columns = row_column_indices(train, user_index, movie_index)
    values = train["rating"].to_numpy(dtype=np.float64)
    global_mean = float(values.mean())

    user_sum = np.zeros(len(user_index), dtype=np.float64)
    user_count = np.zeros(len(user_index), dtype=np.float64)
    np.add.at(user_sum, rows, values - global_mean)
    np.add.at(user_count, rows, 1.0)
    user_bias = user_sum / (user_count + shrinkage)

    residual = values - global_mean - user_bias[rows]
    item_sum = np.zeros(len(movie_index), dtype=np.float64)
    item_count = np.zeros(len(movie_index), dtype=np.float64)
    np.add.at(item_sum, columns, residual)
    np.add.at(item_count, columns, 1.0)
    item_bias = item_sum / (item_count + shrinkage)

    return global_mean, user_bias.astype(np.float32), item_bias.astype(np.float32)


def create_normalized_matrix(
    train: pd.DataFrame,
    user_index: dict[int, int],
    movie_index: dict[int, int],
    global_mean: float,
    user_bias: np.ndarray,
    item_bias: np.ndarray,
) -> np.ndarray:
    """Center observed ratings by all baselines, leaving missing cells as NaN."""
    matrix = np.full((len(user_index), len(movie_index)), np.nan, dtype=np.float32)
    rows, columns = row_column_indices(train, user_index, movie_index)
    values = train["rating"].to_numpy(dtype=np.float32)
    normalized = values - global_mean - user_bias[rows] - item_bias[columns]
    matrix[rows, columns] = normalized
    return matrix


def save_normalized_matrix(matrix: np.ndarray, path: str | Path) -> Path:
    """Write the centered matrix as rounded CSV with empty cells for missing data."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix).to_csv(destination, index_label="user_id", float_format="%.2f")
    return destination


def prepare_data(
    data_dir: str | Path = "data",
    processed_dir: str | Path = "processed",
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Load, split, center, and persist the MovieLens interaction data."""
    ratings, users, movies = load_movielens_1m(data_dir)
    train, test = split_ratings(ratings, test_size=test_size, random_state=random_state)
    user_ids, movie_ids, user_index, movie_index = build_index_maps(ratings)
    global_mean, user_bias, item_bias = compute_baselines(train, user_index, movie_index)
    matrix = create_normalized_matrix(
        train, user_index, movie_index, global_mean, user_bias, item_bias
    )
    save_normalized_matrix(matrix, Path(processed_dir) / "user_item_matrix.csv")

    return PreparedData(
        ratings=ratings,
        train=train,
        test=test,
        users=users,
        movies=movies,
        normalized_matrix=matrix,
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_index=user_index,
        movie_index=movie_index,
        global_mean=global_mean,
        user_bias=user_bias,
        item_bias=item_bias,
    )
