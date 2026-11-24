"""Stage 1: train SVD, evaluate it, and persist its predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.svd_model import SVDRecommender
from utils.matrix_creation import prepare_data

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
N_FACTORS = 50
RANDOM_STATE = 42


def evaluate(
    model: SVDRecommender,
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


def main() -> None:
    """Run data preparation, SVD training, evaluation, and artifact saving."""
    data = prepare_data(ROOT / "data", ROOT / "processed")
    print(f"Prepared {len(data.ratings):,} ratings into {data.normalized_matrix.shape}", flush=True)

    model = SVDRecommender(n_factors=N_FACTORS, random_state=RANDOM_STATE).fit(
        data.normalized_matrix, data.global_mean, data.user_bias, data.item_bias
    )
    rmse, mse = evaluate(model, data.test, data.user_index, data.movie_index)
    print(f"SVD held-out RMSE: {rmse:.4f}", flush=True)

    update_metrics(
        {
            "SVD_RMSE": round(rmse, 4),
            "SVD_MSE": round(mse, 4),
            "n_factors": N_FACTORS,
            "random_state": RANDOM_STATE,
            "n_train_ratings": int(len(data.train)),
            "n_test_ratings": int(len(data.test)),
        }
    )
    np.save(REPORTS / "svd_predictions.npy", model.predictions)
    print("Saved reports/model_metrics.json and reports/svd_predictions.npy", flush=True)


if __name__ == "__main__":
    main()
