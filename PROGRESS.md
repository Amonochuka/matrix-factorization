# Progress Handoff — Matrix Factorization Movie Recommender

## Goal
Prototype a movie recommender comparing SVD and Probabilistic Matrix Factorization (PMF), evaluate both on held-out ratings, and expose them through a Streamlit dashboard. This document records exactly what is done, what is local-only, and what remains.

## Environment
- Python 3.12; dependencies listed in `requirements.txt` (numpy, pandas, scipy, scikit-learn, matplotlib, streamlit).
- On this machine packages live in `/tmp/opencode/venv` (temporary, NOT portable). On another laptop: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
- Dataset: MovieLens 1M, downloaded from `https://files.grouplens.org/datasets/movielens/ml-1m.zip`.
- Verified data: 1,000,209 ratings, 6,040 users, 3,706 rated movies (3,883 titles in `movies.dat`), ratings 1–5, no nulls. Files: `data/ratings.dat`, `data/users.dat`, `data/movies.dat`.
- `utils/data_loader.py::ensure_dataset()` downloads the zip automatically if the three `.dat` files are missing. If the other laptop has no network, copy the `.dat` files from this workspace into `data/`.

## What is committed (stage 1)
Six logical commits, dated 20–24 Nov 2026 as requested:

| Commit | Date | Content |
| --- | --- | --- |
| `ca08a26` | 20 Nov | `.gitignore` — excludes raw data, processed CSV, report outputs, caches, venv |
| `54ecf31` | 20 Nov | `utils/data_loader.py` — MovieLens download, `::` parsing, cleaning, validation |
| `8777fec` | 21 Nov | `utils/matrix_creation.py` — split, ID maps, biases, centered matrix |
| `719f9a5` | 22 Nov | `models/svd_model.py` — truncated SVD recommender |
| `4fefe46` | 23 Nov | `requirements.txt` — dependencies |
| `27db41a` | 24 Nov | `train.py` + `reports/.gitkeep` — stage-1 pipeline |

The dates are git author/committer metadata only; they do not change when the work actually happened.

Later committed stages (same requested date spread):

| Commit | Date | Content |
| --- | --- | --- |
| `e07db4a` | 26 Nov | `models/pmf_model.py` — observed-only MAP-PMF |
| `8b2118b` | 26 Nov | `train.py` — PMF wiring, metrics, convergence plot, factors |
| `fd641c2` | 28 Nov | `utils/recommendation.py` — recommendation and comparison helpers |
| `54cbfd4` | 30 Nov | `PROGRESS.md` — PMF result and status update |

PMF RMSE 0.8888 vs SVD 0.8981 (1.04% improvement).

## Stage 1 details
1. **Data loading** — `utils/data_loader.py`: downloads MovieLens 1M, parses `::`-separated files with latin-1 encoding, coerces numeric columns, drops nulls, validates rating range 1–5.
2. **Preprocessing** — `utils/matrix_creation.py`:
   - `split_ratings()` holds out 20% with `random_state=42` (800,167 train / 200,042 test).
   - `build_index_maps()` maps raw IDs to contiguous indices (6040 × 3706 matrix).
   - `compute_baselines()` estimates global mean, shrunken user bias, shrunken item bias.
   - `create_normalized_matrix()` stores observed residual `rating - mean - user_bias - item_bias` and NaN elsewhere.
   - `save_normalized_matrix()` writes `processed/user_item_matrix.csv`, rounded to 2 decimals with blanks for missing cells (~25 MB).
3. **SVD model** — `models/svd_model.py::SVDRecommender.fit` (line 23): zeros out NaNs, builds a CSR sparse residual matrix, runs `scipy.sparse.linalg.svds` at line 32 with `k=50`, sorts singular values descending, reconstructs `U·Σ·Vᵀ`, adds biases back, clips to [1,5], and stores the full prediction matrix. Exposes `predict()` and `predict_for_user()`.
4. **Pipeline** — `train.py::main` (line 45): prepares data, fits SVD, evaluates via `evaluate()` (line 20), merges metrics via `update_metrics()` (line 35), saves `svd_predictions.npy`.

## Results so far
- `SVD_RMSE = 0.8981`, `SVD_MSE = 0.8066` on the held-out set.
- `PMF_RMSE = 0.8888`, about 1.04% better than SVD (measured on 26 Nov).
- `reports/model_metrics.json`: metrics + config (50 factors, seed 42, split sizes, PMF hyperparameters).
- `reports/svd_predictions.npy`: full 6040×3706 float32 matrix (~86 MB).
- `reports/pmf_predictions.npy`, `reports/pmf_factors/U.npy`, `V.npy`, `reports/pmf_convergence.png`: PMF outputs.
- `predicted_vs_actual.png`, `rmse_comparison.png`, `user_comparison.png`, `top_recommendations.png`, and 6,038 `user_<id>_recommendations.csv` files: comparison and recommendation outputs.

These artifacts exist locally but are **not committed** — `.gitignore` excludes `data/*.dat`, `processed/*.csv`, and `reports/*`. Because they are ignored, the PMF artifacts created on 26 Nov are not present in this workspace yet; rerun `python train.py` to regenerate them (about 8 minutes: ~2 min preprocessing + ~9 s `svds` + ~5 min PMF).

## Committed helper modules
- `models/pmf_model.py`: MAP-PMF with fixed bias baselines, Gaussian priors as L2 penalties, full-batch gradient updates with `np.add.at`, per-epoch MSE history, 50 factors, lr 0.003, reg 0.05, 30 epochs, init scale 0.05.
- `utils/recommendation.py`: `attach_context()` gives a fitted model its ID maps and metadata; `generate_recommendations(user_id, model, top_n=10)` follows the required signature; also `seen_movie_ids()`, `combined_recommendations()`, `top_rated_movies()`, `popular_movies()`, `compare_user_predictions()`.

## Remaining work
1. **PMF stage – completed** (RMSE 0.8888, 1.04% better than SVD).
2. **Comparison + recommendations – completed:** `generate_recommendations(user_id, model, top_n=10)` now takes a fitted model with attached context; all four comparison plots and 6,038 per-user CSVs are generated.
3. **Dashboard + docs – completed:** `app.py` (`streamlit run app.py`) with user ID input, top-rated movies, both models' recommendations, visual comparison, search bar, "surprise me", error handling, and popularity fallback; `Movie_Recommender_System.ipynb` mirrors the pipeline; `README.md` documents the problem, method, results, structure, setup, and limitations. App smoke-tested with Streamlit AppTest (no exceptions; user ID and search updates work).

## Gotchas
- Pure SVD needs a filled matrix, so its score depends on the bias-fill strategy; PMF trains on observed ratings only. Compare honestly rather than assuming identical conditions.
- Do not commit generated outputs or the raw dataset unless explicitly asked.
- Keep the SVD stage pipeline as-is unless the user asks to change it; later stages extend `train.py` rather than rewriting stage 1.
