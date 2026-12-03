"""Turn prediction matrices into ranked, human-readable recommendations."""

from __future__ import annotations

import numpy as np
import pandas as pd

RECOMMENDATION_COLUMNS = ["movie_id", "title", "genres", "predicted_rating"]


def attach_context(model, data, ratings: pd.DataFrame | None = None):
    """Give a fitted model the ID maps and movie metadata needed for recommendations."""
    source = data.ratings if ratings is None else ratings
    model.name = type(model).__name__
    model.user_index = data.user_index
    model.movie_ids = np.asarray(data.movie_ids)
    model.movie_index = data.movie_index
    model.movies = data.movies
    model.title_by_id = dict(zip(data.movies["movie_id"], data.movies["title"]))
    model.genres_by_id = dict(zip(data.movies["movie_id"], data.movies["genres"]))
    model.seen_by_user = source.groupby("user_id")["movie_id"].agg(set).to_dict()
    return model


def generate_recommendations(user_id, model, top_n: int = 10) -> pd.DataFrame:
    """Return the top ``top_n`` movies a user has not seen, using a fitted model."""
    user_id = int(user_id)
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    if user_id not in model.user_index:
        raise KeyError(f"Unknown user_id: {user_id}")

    scores = np.asarray(model.predictions[model.user_index[user_id]], dtype=np.float64).copy()
    seen = model.seen_by_user.get(user_id, set())
    positions = [model.movie_index[raw] for raw in seen if raw in model.movie_index]
    scores[positions] = -np.inf

    candidates = int(np.isfinite(scores).sum())
    if candidates == 0:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    n = min(top_n, candidates)
    top_positions = np.argpartition(-scores, n - 1)[:n]
    top_positions = top_positions[np.argsort(-scores[top_positions])]
    selected_ids = [int(movie_id) for movie_id in model.movie_ids[top_positions]]
    result = pd.DataFrame(
        {
            "movie_id": selected_ids,
            "title": [model.title_by_id.get(movie_id, "") for movie_id in selected_ids],
            "genres": [model.genres_by_id.get(movie_id, "") for movie_id in selected_ids],
            "predicted_rating": scores[top_positions],
        }
    )
    return result[RECOMMENDATION_COLUMNS].reset_index(drop=True)


def seen_movie_ids(ratings: pd.DataFrame, user_id: int) -> set[int]:
    """Return every movie the user has already rated."""
    mask = ratings["user_id"] == int(user_id)
    return set(ratings.loc[mask, "movie_id"].astype(int))


def _fill_missing_title_genres(merged: pd.DataFrame, movies_dict: dict[int, str], genres_dict: dict[int, str]) -> pd.DataFrame:
    """Fill NaN title/genres from the shared movies dict after a combined merge."""
    merged["title"] = merged["title"].fillna(merged["movie_id"].map(movies_dict).fillna(""))
    merged["genres"] = merged["genres"].fillna(merged["movie_id"].map(genres_dict).fillna(""))
    return merged


def combined_recommendations(user_id, svd_model, pmf_model, top_n: int = 10) -> pd.DataFrame:
    """Merge both models' top lists for one user into a single ranked table."""
    svd = generate_recommendations(user_id, svd_model, top_n)
    pmf = generate_recommendations(user_id, pmf_model, top_n)
    merged = svd[["movie_id", "title", "genres", "predicted_rating"]].merge(
        pmf[["movie_id", "predicted_rating"]],
        on="movie_id",
        how="outer",
        suffixes=("_svd", "_pmf"),
    )
    merged["rank_score"] = merged[
        ["predicted_rating_svd", "predicted_rating_pmf"]
    ].max(axis=1)
    merged = merged.nlargest(top_n, "rank_score").drop(columns="rank_score")
    merged.insert(0, "rank", np.arange(1, len(merged) + 1))
    merged = _fill_missing_title_genres(
        merged,
        svd_model.title_by_id,
        svd_model.genres_by_id,
    )
    return merged[
        [
            "rank",
            "movie_id",
            "title",
            "genres",
            "predicted_rating_svd",
            "predicted_rating_pmf",
        ]
    ].reset_index(drop=True)


def top_rated_movies(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the user's highest-rated movies, newest first on ties."""
    user_ratings = ratings.loc[
        ratings["user_id"] == int(user_id), ["movie_id", "rating", "timestamp"]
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
    user_id = int(user_id)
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
