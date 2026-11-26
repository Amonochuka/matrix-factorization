"""Stage 1: train SVD, evaluate it, and persist its predictions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.pmf_model import PMFRecommender
from models.svd_model import SVDRecommender
from utils.matrix_creation import prepare_data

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
    print("Saved predictions, PMF factors, convergence plot, and metrics", flush=True)


if __name__ == "__main__":
    main()
