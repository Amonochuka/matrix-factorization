"""Train SVD and PMF, evaluate them, and persist report artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.pmf_model import PMFRecommender
from models.svd_model import SVDRecommender
from utils.matrix_creation import prepare_data
from utils.recommendation import (
    attach_context,
    combined_recommendations,
    compare_user_predictions,
    generate_recommendations,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
N_FACTORS = 50
RANDOM_STATE = 42
PMF_LEARNING_RATE = 0.003
PMF_REGULARIZATION = 0.05
PMF_EPOCHS = 30
PMF_INIT_SCALE = 0.05


def evaluate(
    model: SVDRecommender | PMFRecommender,
    test: pd.DataFrame,
    user_index: dict[int, int],
    movie_index: dict[int, int],
) -> tuple[float, float]:
    """Compute held-out RMSE and MSE from the full prediction matrix."""
    rows = test["user_id"].map(user_index).to_numpy(dtype=np.int32)
    columns = test["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
    actual = test["rating"].to_numpy(dtype=np.float32)
    predicted = model.predictions[rows, columns]
    mse = float(np.mean((actual - predicted) ** 2))
    return float(np.sqrt(mse)), mse


def update_metrics(values: dict) -> dict:
    """Append metrics to the JSON report without dropping earlier stages."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "model_metrics.json"
    metrics = json.loads(path.read_text()) if path.is_file() else {}
    metrics.update(values)
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def save_convergence_plot(history: list[float], path: Path) -> None:
    """Plot PMF training MSE by epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot(np.arange(1, len(history) + 1), history)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Train MSE")
    axis.set_title("PMF convergence")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_predicted_vs_actual(
    actual: np.ndarray, svd: np.ndarray, pmf: np.ndarray, path: Path
) -> None:
    """Scatter held-out ratings against predictions from both models."""
    sample = np.random.default_rng(RANDOM_STATE).choice(
        len(actual), size=min(5000, len(actual)), replace=False
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, predictions, name, color in zip(
        axes, (svd, pmf), ("SVD", "PMF"), ("#c05621", "#2f855a")
    ):
        axis.scatter(actual[sample], predictions[sample], s=12, alpha=0.25, color=color)
        axis.plot([1, 5], [1, 5], "--", color="black", linewidth=1)
        axis.set(xlabel="Actual rating", ylabel="Predicted rating", title=f"{name}: predicted vs actual")
        axis.set_xlim(1, 5)
        axis.set_ylim(1, 5)
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_rmse_comparison(svd_rmse: float, pmf_rmse: float, path: Path) -> None:
    """Bar chart comparing the two held-out RMSE values."""
    figure, axis = plt.subplots(figsize=(6, 5))
    values = [svd_rmse, pmf_rmse]
    bars = axis.bar(["SVD", "PMF"], values, color=["#c05621", "#2f855a"])
    axis.set(ylabel="RMSE (stars)", title="Test RMSE comparison", ylim=(0, max(values) * 1.2))
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_user_comparison(comparison: pd.DataFrame, user_id: int, path: Path) -> None:
    """Grouped bars showing the largest SVD/PMF disagreements for one user."""
    plot_data = comparison.assign(
        gap=(comparison["pmf_prediction"] - comparison["svd_prediction"]).abs()
    ).nlargest(10, "gap")
    if plot_data.empty:
        return
    labels = [str(title)[:28] for title in plot_data["title"]]
    positions = np.arange(len(labels))
    width = 0.27
    figure, axis = plt.subplots(figsize=(12, 5))
    for offset, column, label, color in zip(
        (-width, 0.0, width),
        ("rating", "svd_prediction", "pmf_prediction"),
        ("Actual", "SVD", "PMF"),
        ("#3182ce", "#c05621", "#2f855a"),
    ):
        axis.bar(positions + offset, plot_data[column], width, label=label, color=color)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axis.set(ylabel="Rating", title=f"SVD vs PMF for user {user_id}")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_top_recommendations(svd_model, pmf_model, user_ids: np.ndarray, path: Path) -> None:
    """Count how often movies appear in top-10 lists across sampled users."""
    counts: dict[int, int] = {}
    for user_id in user_ids[:50]:
        for frame in (
            generate_recommendations(int(user_id), svd_model, 10),
            generate_recommendations(int(user_id), pmf_model, 10),
        ):
            for movie_id in frame["movie_id"]:
                movie_id = int(movie_id)
                counts[movie_id] = counts.get(movie_id, 0) + 1
    if not counts:
        return
    top = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:15]
    titles = dict(zip(svd_model.movies["movie_id"], svd_model.movies["title"]))
    labels = [str(titles.get(movie_id, movie_id))[:40] for movie_id, _ in top][::-1]
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(labels, [count for _, count in top][::-1], color="#805ad5")
    axis.set(xlabel="Appearances in top-10 lists", title="Most frequent recommendations (50 sampled users)")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    """Run data preparation, both models, evaluation, and artifact saving."""
    data = prepare_data(ROOT / "data", ROOT / "processed")
    print(f"Prepared {len(data.ratings):,} ratings into {data.normalized_matrix.shape}", flush=True)

    svd = SVDRecommender(n_factors=N_FACTORS, random_state=RANDOM_STATE).fit(
        data.normalized_matrix, data.global_mean, data.user_bias, data.item_bias
    )
    svd_rmse, svd_mse = evaluate(svd, data.test, data.user_index, data.movie_index)
    print(f"SVD held-out RMSE: {svd_rmse:.4f}", flush=True)

    pmf = PMFRecommender(
        n_factors=N_FACTORS,
        learning_rate=PMF_LEARNING_RATE,
        regularization=PMF_REGULARIZATION,
        n_epochs=PMF_EPOCHS,
        init_scale=PMF_INIT_SCALE,
        random_state=RANDOM_STATE,
    ).fit(
        data.train,
        data.user_index,
        data.movie_index,
        data.global_mean,
        data.user_bias,
        data.item_bias,
    )
    pmf_rmse, pmf_mse = evaluate(pmf, data.test, data.user_index, data.movie_index)
    print(f"PMF held-out RMSE: {pmf_rmse:.4f}", flush=True)
    print(
        f"PMF train MSE: {pmf.history[0]:.4f} -> {pmf.history[-1]:.4f}",
        flush=True,
    )

    improvement = (svd_rmse - pmf_rmse) / svd_rmse * 100
    update_metrics(
        {
            "SVD_RMSE": round(svd_rmse, 4),
            "SVD_MSE": round(svd_mse, 4),
            "PMF_RMSE": round(pmf_rmse, 4),
            "PMF_MSE": round(pmf_mse, 4),
            "PMF_vs_SVD_improvement_%": round(improvement, 2),
            "n_factors": N_FACTORS,
            "random_state": RANDOM_STATE,
            "pmf_learning_rate": PMF_LEARNING_RATE,
            "pmf_regularization": PMF_REGULARIZATION,
            "pmf_epochs": PMF_EPOCHS,
            "pmf_init_scale": PMF_INIT_SCALE,
            "n_train_ratings": int(len(data.train)),
            "n_test_ratings": int(len(data.test)),
        }
    )

    factors_dir = REPORTS / "pmf_factors"
    factors_dir.mkdir(parents=True, exist_ok=True)
    np.save(REPORTS / "svd_predictions.npy", svd.predictions)
    np.save(REPORTS / "pmf_predictions.npy", pmf.predictions)
    np.save(factors_dir / "U.npy", pmf.user_factors)
    np.save(factors_dir / "V.npy", pmf.item_factors)
    save_convergence_plot(pmf.history, REPORTS / "pmf_convergence.png")

    attach_context(svd, data)
    attach_context(pmf, data)

    rows = data.test["user_id"].map(data.user_index).to_numpy(dtype=np.int32)
    columns = data.test["movie_id"].map(data.movie_index).to_numpy(dtype=np.int32)
    actual = data.test["rating"].to_numpy(dtype=np.float32)
    plot_predicted_vs_actual(
        actual,
        svd.predictions[rows, columns],
        pmf.predictions[rows, columns],
        REPORTS / "predicted_vs_actual.png",
    )
    plot_rmse_comparison(svd_rmse, pmf_rmse, REPORTS / "rmse_comparison.png")

    evaluated_users = np.sort(data.test["user_id"].unique())
    for user_id in evaluated_users:
        frame = combined_recommendations(int(user_id), svd, pmf, 10)
        frame.insert(0, "user_id", int(user_id))
        frame.to_csv(REPORTS / f"user_{int(user_id)}_recommendations.csv", index=False)
    print(f"Wrote {len(evaluated_users):,} per-user recommendation files", flush=True)

    counts = data.test.groupby("user_id").size()
    selected_user = int(counts.idxmax())
    comparison = compare_user_predictions(
        selected_user,
        data.test,
        svd.predictions,
        pmf.predictions,
        data.user_index,
        data.movie_index,
        data.movies,
    )
    plot_user_comparison(comparison, selected_user, REPORTS / "user_comparison.png")
    plot_top_recommendations(svd, pmf, evaluated_users, REPORTS / "top_recommendations.png")
    print("Saved comparison plots and per-user recommendations", flush=True)


if __name__ == "__main__":
    main()
