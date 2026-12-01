# Matrix Factorization Movie Recommender

An educational prototype that compares two matrix-factorization approaches — **Singular Value Decomposition (SVD)** and **Probabilistic Matrix Factorization (PMF)** — on the MovieLens 1M dataset, then exposes both through an interactive Streamlit dashboard.

## The problem

A streaming platform has a huge user–movie ratings table that is almost entirely empty. We want to predict how a user would rate movies they have not seen, and turn those predictions into a ranked recommendation list. Matrix factorization assumes a small number of hidden factors (tastes / movie traits) explain the observed ratings, so a rating is approximated by `global mean + user bias + movie bias + user_factor · movie_factor`.

## What this project does

1. Downloads and cleans MovieLens 1M, then builds a 6040 × 3706 user–item matrix.
2. Holds out 20% of individual ratings with `random_state=42` so both models are scored fairly.
3. Fits SVD on bias-centered residuals with `scipy.sparse.linalg.svds`.
4. Fits PMF on observed ratings only, using Gaussian priors as L2 regularization and logging MSE each epoch.
5. Computes RMSE/MSE on the held-out set and writes JSON metrics, prediction matrices, factors, and plots.
6. Generates top-10 recommendations per user and serves everything in `app.py`.

## Dataset

- Source: [MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip) from GroupLens.
- Files: `data/ratings.dat`, `data/users.dat`, `data/movies.dat` (`::` separated).
- 1,000,209 ratings, 6,040 users, 3,706 movies with ratings, ratings 1–5, no nulls after validation.
- `utils/data_loader.py::ensure_dataset()` downloads the zip automatically if the files are absent.

## Method

**Preprocessing** (`utils/matrix_creation.py`)
- `train_test_split(..., random_state=42)` operates on individual ratings, so no held-out cell leaks into training.
- Raw IDs are mapped to contiguous matrix indices.
- Baselines are estimated with shrinkage: global mean, user bias, item bias.
- `user_item_matrix.csv` stores observed residuals (`rating - mean - user_bias - item_bias`) and blanks for missing cells, rounded to two decimals to keep the file ~25 MB.

**SVD** (`models/svd_model.py`)
- Missing cells are treated as zero residual, the matrix is converted to CSR, and `svds` computes a rank-50 approximation.
- Singular values are sorted descending; the reconstruction `U·Σ·Vᵀ` is added back to the baselines and clipped to [1, 5].
- This is deterministic and fast, but it treats filled cells as if they were real observations.

**PMF** (`models/pmf_model.py`)
- MAP formulation: Gaussian priors on latent factors become L2 penalties; rating noise is implicit in the squared error.
- Trains only on observed ratings with the baselines held fixed, using full-batch gradient updates (`np.add.at`) and learning-rate decay `lr / sqrt(epoch)`.
- Configuration: 50 factors, learning rate 0.003, regularization 0.05, 30 epochs, initialization scale 0.05, seed 42.
- `history` logs mean squared error at every epoch, which drives the convergence plot.

**Evaluation**
- RMSE and MSE are computed on the same 200,042 held-out ratings for both models.
- Baselines and split are identical; the only difference is how each model handles the missing entries and regularization.
- Ranking-oriented checks (top-10 overlap, per-user disagreement) complement the scalar error metrics.

## Results

| Model | Test RMSE | Test MSE |
| --- | ---: | ---: |
| SVD | 0.8981 | 0.8066 |
| PMF | 0.8888 | 0.7899 |

PMF is about **1.04% better** by RMSE. That is a real but modest gain: both models are close to the irreducible noise floor of 1–5 star ratings. The SVD number depends on the bias-fill strategy (zero fill would be much worse), while PMF never sees the missing cells, so the comparison should be read as "two reasonable pipelines," not a perfectly controlled experiment. PMF training MSE falls from 0.8398 to 0.5698 across 30 epochs.

## Project structure

```
matrix-factorization/
├── data/                  # raw MovieLens .dat files (downloadable, git-ignored)
├── processed/             # normalized user_item_matrix.csv (generated, git-ignored)
├── models/
│   ├── svd_model.py       # truncated SVD recommender
│   └── pmf_model.py       # MAP-PMF recommender
├── utils/
│   ├── data_loader.py     # download + parse + validate
│   ├── matrix_creation.py # split, baselines, normalized matrix
│   └── recommendation.py  # ranking, comparison, cold-start helpers
├── reports/               # generated metrics, predictions, factors, plots, per-user CSVs
├── train.py               # offline training + reporting pipeline
├── app.py                 # Streamlit dashboard
├── Movie_Recommender_System.ipynb
├── PROGRESS.md            # handoff notes and timeline
├── requirements.txt
└── README.md
```

## Setup and running

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# raw data: either copy the three .dat files into data/, or let the loader download them
python train.py            # regenerate processed/ and reports/ (~8 minutes)
streamlit run app.py       # open the dashboard in a browser
```

Generated files are intentionally git-ignored: `data/*.dat`, `processed/*.csv`, `reports/*`. The notebook mirrors the pipeline for interactive exploration.

## Dashboard

`app.py` provides:
- user ID input with validation, plus a "Surprise me" button;
- that user's highest-rated movies;
- side-by-side SVD and PMF top-*N* recommendations;
- a bar chart of the largest SVD/PMF disagreements against held-out ground truth;
- RMSE metrics, PMF convergence, RMSE comparison, and predicted-vs-actual plots;
- a movie title search box showing both models' predicted ratings for the selected user;
- a popularity fallback when a user has no ratings.

## Limitations and next steps

- **Cold start:** a brand-new user has no latent vector, so MF cannot personalize; the app falls back to popular movies until a few ratings exist.
- **Interpretability:** latent coordinates are mathematical axes, not guaranteed to be human-readable genres.
- **Efficiency:** PMF uses ~10 s per epoch on the full dataset; a sparse-indicator matmul could speed it up, but was avoided because the current version reproduces the reported result.
- **Fairness of comparison:** SVD depends on imputation; PMF does not. A stronger study would tune both on a validation split and repeat across seeds.
