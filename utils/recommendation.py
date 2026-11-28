"""Turn prediction matrices into ranked, human-readable recommendations."""

from __future__ import annotations

import numpy as np
import pandas as pd

RECOMMENDATION_COLUMNS = ["movie_id", "title", "genres", "predicted_rating"]


def attach_context(movie_ids: np.ndarray, movies: pd.DataFrame) -> pd.DataFrame:
    """Attach titles and genres to an ordered collection of movie IDs."""
    unique_ids = pd.Index(np.asarray(movie_ids, dtype=np.int32))
    return (
        movies.set_index("movie_id")
        .reindex(unique_ids)
        .reset_index()
        .rename(columns={"index": "movie_id"})
    )


def seen_movie_ids(ratings: pd.DataFrame, user_id: int) -> set[int]:
    """Return every movie the user has already rated."""
    mask = ratings["user_id"] == user_id
    return set(ratings.loc[mask, "movie_id"].astype(int))


def generate_recommendations(
    user_id: int,
    predictions: np.ndarray,
    user_index: dict[int, int],
    movie_ids: np.ndarray,
    movie_index: dict[int, int],
    movies: pd.DataFrame,
    seen_ids: set[int] | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Rank unseen movies by predicted rating for one user."""
    if user_id not in user_index:
        raise KeyError(f"Unknown user_id: {user_id}")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    scores = predictions[user_index[user_id]].copy()
    if seen_ids:
        positions = [movie_index[movie_id] for movie_id in seen_ids if movie_id in movie_index]
        scores[positions] = -np.inf

    n_candidates = int(np.isfinite(scores).sum())
    if n_candidates == 0:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    n = min(top_n, n_candidates)
    top_positions = np.argpartition(-scores, n - 1)[:n]
    top_positions = top_positions[np.argsort(-scores[top_positions])]

    result = pd.DataFrame(
        {
            "movie_id": movie_ids[top_positions],
            "predicted_rating": scores[top_positions],
        }
    )
    result = result.merge(movies, on="movie_id", how="left")
    return result[RECOMMENDATION_COLUMNS].reset_index(drop=True)


def top_rated_movies(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the user's highest-rated movies, newest first on ties."""
    user_ratings = ratings.loc[
        ratings["user_id"] == user_id, ["movie_id", "rating", "timestamp"]
    ]
    if user_ratings.empty:
        return pd.DataFrame(columns=["movie_id", "title", "genres", "rating", "timestamp"])

    user_ratings = user_ratings.sort_values(
        ["rating", "timestamp"], ascending=[False, False]
    ).head(top_n)
    result = user_ratings.merge(movies, on="movie_id", how="left")
    return result[
        ["movie_id", "title", "genres", "rating", "timestamp"]
    ].reset_index(drop=True)


def popular_movies(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
    min_ratings: int = 50,
) -> pd.DataFrame:
    """Return broadly popular movies for cold-start users."""
    stats = (
        train.groupby("movie_id")
        .agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
        .reset_index()
    )
    stats = stats[stats["rating_count"] >= min_ratings]
    stats = stats.sort_values(
        ["rating_count", "mean_rating"], ascending=[False, False]
    ).head(top_n)
    result = stats.merge(movies, on="movie_id", how="left")
    return result[
        ["movie_id", "title", "genres", "rating_count", "mean_rating"]
    ].reset_index(drop=True)


def compare_user_predictions(
    user_id: int,
    test: pd.DataFrame,
    svd_predictions: np.ndarray,
    pmf_predictions: np.ndarray,
    user_index: dict[int, int],
    movie_index: dict[int, int],
    movies: pd.DataFrame,
) -> pd.DataFrame:
    """Compare SVD and PMF predictions against one user's held-out ratings."""
    if user_id not in user_index:
        raise KeyError(f"Unknown user_id: {user_id}")

    user_test = test.loc[test["user_id"] == user_id, ["movie_id", "rating"]]
    if user_test.empty:
        return pd.DataFrame(
            columns=[
                "movie_id",
                "title",
                "genres",
                "rating",
                "svd_prediction",
                "pmf_prediction",
                "svd_error",
                "pmf_error",
            ]
        )

    rows = user_index[user_id]
    columns = user_test["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
    result = user_test.copy()
    result["svd_prediction"] = svd_predictions[rows, columns]
    result["pmf_prediction"] = pmf_predictions[rows, columns]
    result["svd_error"] = result["svd_prediction"] - result["rating"]
    result["pmf_error"] = result["pmf_prediction"] - result["rating"]
    result = result.merge(movies, on="movie_id", how="left")
    return result[
        [
            "movie_id",
            "title",
            "genres",
            "rating",
            "svd_prediction",
            "pmf_prediction",
            "svd_error",
            "pmf_error",
        ]
    ].reset_index(drop=True)
