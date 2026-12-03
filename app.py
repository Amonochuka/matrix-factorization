"""Interactive Streamlit dashboard for SVD and PMF movie recommendations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import streamlit as st

from utils.data_loader import load_movielens_1m
from utils.matrix_creation import build_index_maps, split_ratings
from utils.recommendation import (
    attach_context,
    compare_user_predictions,
    generate_recommendations,
    popular_movies,
    top_rated_movies,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
REQUIRED_ARTIFACTS = [
    REPORTS / "model_metrics.json",
    REPORTS / "svd_predictions.npy",
    REPORTS / "pmf_predictions.npy",
    REPORTS / "pmf_convergence.png",
]


@st.cache_resource
def load_state():
    """Load ratings, prediction matrices, and metadata once per session."""
    missing = [path.name for path in REQUIRED_ARTIFACTS if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing artifacts: " + ", ".join(missing) + ". Run `python train.py` first."
        )

    ratings, users, movies = load_movielens_1m(ROOT / "data")
    train, test = split_ratings(ratings)
    user_ids, movie_ids, user_index, movie_index = build_index_maps(ratings)
    data = SimpleNamespace(
        ratings=ratings,
        train=train,
        test=test,
        users=users,
        movies=movies,
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_index=user_index,
        movie_index=movie_index,
    )

    svd = attach_context(
        SimpleNamespace(predictions=np.load(REPORTS / "svd_predictions.npy", mmap_mode="r")),
        data,
    )
    pmf = attach_context(
        SimpleNamespace(predictions=np.load(REPORTS / "pmf_predictions.npy", mmap_mode="r")),
        data,
    )
    metrics = json.loads((REPORTS / "model_metrics.json").read_text())
    return data, svd, pmf, metrics


def show_metrics(metrics: dict) -> None:
    """Display the held-out scores and model comparison."""
    col1, col2, col3 = st.columns(3)
    col1.metric("SVD RMSE", f"{metrics.get('SVD_RMSE', float('nan')):.4f}")
    col2.metric("PMF RMSE", f"{metrics.get('PMF_RMSE', float('nan')):.4f}")
    col3.metric("PMF improvement", f"{metrics.get('PMF_vs_SVD_improvement_%', float('nan')):+.2f}%")


def show_user_comparison(user_id: int, data, svd, pmf, top_n: int) -> None:
    """Plot actual ratings against both models' predictions for one user."""
    comparison = compare_user_predictions(
        user_id,
        data.test,
        svd.predictions,
        pmf.predictions,
        data.user_index,
        data.movie_index,
        data.movies,
    )
    if comparison.empty:
        st.info("No held-out ratings for this user, so there is no comparison plot.")
        return
    plot_data = comparison.assign(
        gap=(comparison["pmf_prediction"] - comparison["svd_prediction"]).abs()
    ).nlargest(top_n, "gap")
    chart_data = plot_data.set_index("title")[
        ["rating", "svd_prediction", "pmf_prediction"]
    ]
    st.bar_chart(chart_data)
    st.caption("Movies chosen by largest SVD/PMF disagreement; rating is the held-out ground truth.")


def show_search(user_id: int, data, svd, pmf) -> None:
    """Look up a movie title and show both models' scores for this user."""
    query = st.sidebar.text_input("Search movies by title")
    if not query.strip():
        return
    matches = data.movies.loc[
        data.movies["title"].str.contains(query, case=False, regex=False, na=False)
    ].head(8)
    if matches.empty:
        st.sidebar.info("No matching titles.")
        return
    user_row = data.user_index[user_id]
    first_movie = int(matches.iloc[0]["movie_id"])
    movie_column = data.movie_index.get(first_movie)
    if movie_column is None:
        st.sidebar.info("Selected movie not in training set (no ratings).")
        return
    st.sidebar.caption(
        f"Predicted for you: SVD {float(svd.predictions[user_row, movie_column]):.2f}, "
        f"PMF {float(pmf.predictions[user_row, movie_column]):.2f}."
    )
    st.sidebar.dataframe(matches[["movie_id", "title", "genres"]], hide_index=True)


def main() -> None:
    """Render the dashboard."""
    st.set_page_config(page_title="Movie Recommender", layout="wide")
    st.title("Movie Recommender — SVD vs PMF")
    st.caption("Personalized recommendations from matrix factorization, with a side-by-side model comparison.")

    try:
        data, svd, pmf, metrics = load_state()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    if "user_id" not in st.session_state:
        st.session_state.user_id = int(data.user_ids[0])

    if st.sidebar.button("Surprise me"):
        st.session_state.user_id = int(
            np.random.default_rng().choice(data.user_ids)
        )
        st.rerun()

    user_id = st.sidebar.number_input(
        "User ID",
        min_value=int(data.user_ids.min()),
        max_value=int(data.user_ids.max()),
        value=st.session_state.user_id,
        step=1,
    )
    st.session_state.user_id = int(user_id)
    top_n = st.sidebar.slider("Recommendations to show", min_value=5, max_value=20, value=10)

    if user_id not in data.user_index:
        st.error(f"User {user_id} is not in the dataset. Try an ID between {data.user_ids.min()} and {data.user_ids.max()}.")
        st.stop()

    show_search(user_id, data, svd, pmf)
    show_metrics(metrics)

    st.header(f"User {user_id}")
    st.subheader("Highest-rated movies by this user")
    top_rated = top_rated_movies(user_id, data.ratings, data.movies, top_n)
    if top_rated.empty:
        st.info("This user has no ratings (cold start).")
    else:
        st.dataframe(top_rated, hide_index=True)

    st.subheader("Recommended movies")
    svd_column, pmf_column = st.columns(2)
    with svd_column:
        st.markdown("**SVD**")
        svd_recs = generate_recommendations(user_id, svd, top_n)
        if svd_recs.empty:
            st.info("No candidates.")
        else:
            st.dataframe(svd_recs, hide_index=True)
    with pmf_column:
        st.markdown("**PMF**")
        pmf_recs = generate_recommendations(user_id, pmf, top_n)
        if pmf_recs.empty:
            st.info("No candidates.")
        else:
            st.dataframe(pmf_recs, hide_index=True)

    if top_rated.empty:
        st.subheader("Popularity fallback for cold-start users")
        st.dataframe(popular_movies(data.train, data.movies, top_n), hide_index=True)

    st.subheader("SVD vs PMF predictions for this user")
    show_user_comparison(user_id, data, svd, pmf, top_n)

    st.subheader("Model diagnostics")
    diag_col1, diag_col2 = st.columns(2)
    diag_col1.image(REPORTS / "pmf_convergence.png", caption="PMF training MSE by epoch")
    diag_col2.image(REPORTS / "rmse_comparison.png", caption="Held-out RMSE by model")
    st.image(REPORTS / "predicted_vs_actual.png", caption="Predicted vs actual held-out ratings")


if __name__ == "__main__":
    main()
