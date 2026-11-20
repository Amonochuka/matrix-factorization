"""Download, validate, and parse the MovieLens 1M rating files."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA_FILES = ("ratings.dat", "users.dat", "movies.dat")


def ensure_dataset(data_dir: str | Path = "data") -> Path:
    """Return a directory holding the raw .dat files, downloading them if absent."""
    directory = Path(data_dir)
    if all((directory / name).is_file() for name in DATA_FILES):
        return directory

    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for name in DATA_FILES:
            (directory / name).write_bytes(archive.read(f"ml-1m/{name}"))
    return directory


def _read_dat(path: Path, columns: list[str]) -> pd.DataFrame:
    """Parse a ``::`` separated MovieLens file with latin-1 encoded text."""
    return pd.read_csv(
        path,
        sep="::",
        engine="python",
        header=None,
        names=columns,
        encoding="latin-1",
    )


def load_ratings(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load ratings with numeric coercion, null removal, and range validation."""
    path = ensure_dataset(data_dir) / "ratings.dat"
    frame = _read_dat(path, ["user_id", "movie_id", "rating", "timestamp"])
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(frame.columns))
    frame = frame[(frame["rating"] >= 1) & (frame["rating"] <= 5)]
    frame = frame.astype(
        {"user_id": "int32", "movie_id": "int32", "rating": "float32", "timestamp": "int64"}
    )
    return frame.reset_index(drop=True)


def load_users(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load user demographics."""
    path = ensure_dataset(data_dir) / "users.dat"
    frame = _read_dat(path, ["user_id", "gender", "age", "occupation", "zip_code"])
    frame["user_id"] = pd.to_numeric(frame["user_id"], errors="coerce")
    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    frame = frame.dropna(subset=["user_id", "age"])
    frame = frame.astype({"user_id": "int32", "age": "int32"})
    return frame.reset_index(drop=True)


def load_movies(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load movie titles and genre labels."""
    path = ensure_dataset(data_dir) / "movies.dat"
    frame = _read_dat(path, ["movie_id", "title", "genres"])
    frame["movie_id"] = pd.to_numeric(frame["movie_id"], errors="coerce")
    frame = frame.dropna(subset=["movie_id", "title", "genres"])
    frame = frame.astype({"movie_id": "int32"})
    return frame.reset_index(drop=True)


def load_movielens_1m(
    data_dir: str | Path = "data",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ratings, users, and movies together, failing on empty inputs."""
    ratings = load_ratings(data_dir)
    users = load_users(data_dir)
    movies = load_movies(data_dir)
    if ratings.empty or users.empty or movies.empty:
        raise ValueError("MovieLens files are empty or missing required columns")
    return ratings, users, movies
