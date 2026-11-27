"""Data loading, caching, popularity segmentation, and temporal train/test splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pyarrow.csv as pv
from scipy import sparse

from src.config import (
    CACHE_DIR,
    HEAD_CUM_SHARE,
    MIN_USER_POS_FOR_SPLIT,
    MOVIES_CSV,
    POS_RATING_THRESHOLD,
    RATINGS_CSV,
    TAGS_CSV,
    TEST_HOLDOUT_K,
)


@dataclass
class DatasetBundle:
    movies: pd.DataFrame          # indexed by movie_idx (0..n_movies-1)
    tags_text: list[str]          # length n_movies, combined genres + tags per movie
    train_matrix: sparse.csr_matrix  # (n_users, n_movies) float32 positive-weighted interactions
    train_pop: np.ndarray         # (n_movies,) int32 interaction counts in train
    is_head: np.ndarray           # (n_movies,) bool
    is_tail: np.ndarray           # (n_movies,) bool (not head)
    user_ids: np.ndarray          # (n_users,) original userId
    movie_ids: np.ndarray         # (n_movies,) original movieId
    user_id_to_idx: dict[int, int]
    movie_id_to_idx: dict[int, int]
    test_user_idx: np.ndarray     # (n_test_users,)
    test_pos_items: list[np.ndarray]  # ground-truth held-out movie_idx per test user


def _build_and_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("Reading CSVs with PyArrow...")
    movies = pv.read_csv(MOVIES_CSV).to_pandas()
    movies["movieId"] = movies["movieId"].astype(np.int32)
    movies = movies.sort_values("movieId").reset_index(drop=True)
    movies["movie_idx"] = np.arange(len(movies), dtype=np.int32)

    movie_id_to_idx = dict(zip(movies["movieId"].tolist(), movies["movie_idx"].tolist()))

    ratings = pv.read_csv(RATINGS_CSV).to_pandas()
    ratings["userId"] = ratings["userId"].astype(np.int32)
    ratings["movieId"] = ratings["movieId"].astype(np.int32)
    ratings["rating"] = ratings["rating"].astype(np.float32)
    ratings["timestamp"] = ratings["timestamp"].astype(np.int64)

    # Map userId and movieId to contiguous indices
    unique_users = np.sort(ratings["userId"].unique()).astype(np.int32)
    user_idx = np.searchsorted(unique_users, ratings["userId"].to_numpy()).astype(np.int32)
    movie_idx = ratings["movieId"].map(movie_id_to_idx).to_numpy(dtype=np.int32)

    ratings["user_idx"] = user_idx
    ratings["movie_idx"] = movie_idx

    # Sort by (user_idx, timestamp) for temporal holdout
    print("Sorting 32M ratings by (user_idx, timestamp)...")
    ratings.sort_values(["user_idx", "timestamp"], kind="mergesort", inplace=True)
    ratings.reset_index(drop=True, inplace=True)

    # Identify positive ratings and hold out last TEST_HOLDOUT_K positive ratings
    # for users with >= MIN_USER_POS_FOR_SPLIT positive ratings.
    is_pos = ratings["rating"].to_numpy() >= POS_RATING_THRESHOLD
    pos_positions = np.flatnonzero(is_pos)
    pos_users = ratings["user_idx"].to_numpy()[pos_positions]

    # Count positive ratings per user using bincount
    n_users = len(unique_users)
    pos_counts = np.bincount(pos_users, minlength=n_users)

    # Compute reverse rank within each user's positive ratings
    # Since pos_users is sorted ascending, group boundaries are easy:
    user_pos_offsets = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(pos_counts, out=user_pos_offsets[1:])
    # Position within user's positive list: idx - user_pos_offsets[u]
    pos_rank_from_end = (user_pos_offsets[pos_users + 1] - 1) - np.arange(len(pos_positions), dtype=np.int64)

    eligible_user = pos_counts[pos_users] >= MIN_USER_POS_FOR_SPLIT
    is_test_pos = eligible_user & (pos_rank_from_end < TEST_HOLDOUT_K)

    test_mask = np.zeros(len(ratings), dtype=bool)
    test_mask[pos_positions[is_test_pos]] = True

    train_df = ratings[~test_mask]
    test_df = ratings[test_mask]

    print(f"Train interactions: {len(train_df):,} | Test interactions: {len(test_df):,}")

    # Build sparse CSR matrix for train using positive-shifted ratings:
    # Keep ratings >= 3.0 as positive signal weighted by (rating - 2.5)
    # so 5.0 -> 2.5, 4.0 -> 1.5, 3.0 -> 0.5, and negative ratings (<3.0) are omitted from positive implicit matrix
    pos_train = train_df[train_df["rating"] >= 3.0]
    weights = (pos_train["rating"].to_numpy(dtype=np.float32) - 2.5).astype(np.float32)
    n_movies = len(movies)
    train_matrix = sparse.csr_matrix(
        (weights, (pos_train["user_idx"].to_numpy(), pos_train["movie_idx"].to_numpy())),
        shape=(n_users, n_movies),
        dtype=np.float32,
    )
    train_matrix.sum_duplicates()

    # Popularity based on all positive training interactions
    train_pop = np.asarray(train_matrix.getnnz(axis=0), dtype=np.int32)

    # Segment Head vs Tail using cumulative share of positive interactions
    order = np.argsort(-train_pop)
    sorted_pop = train_pop[order].astype(np.float64)
    total_pop = sorted_pop.sum()
    cum_share = np.cumsum(sorted_pop) / max(total_pop, 1.0)
    n_head = int(np.searchsorted(cum_share, HEAD_CUM_SHARE) + 1)
    is_head = np.zeros(n_movies, dtype=bool)
    is_head[order[:n_head]] = True
    is_tail = ~is_head

    print(f"Head movies ({HEAD_CUM_SHARE*100:.0f}% of interactions): {is_head.sum():,} | Tail movies: {is_tail.sum():,}")

    # Aggregate tags + genres per movie
    print("Aggregating genres and tags...")
    tags = pv.read_csv(TAGS_CSV).to_pandas()
    tags["movieId"] = tags["movieId"].astype(np.int32)
    tags["tag"] = tags["tag"].fillna("").astype(str).str.lower().str.strip()
    tags = tags[tags["tag"] != ""]
    tags_grouped = tags.groupby("movieId")["tag"].apply(lambda s: " ".join(s)).to_dict()

    genres_clean = movies["genres"].fillna("").str.replace("|", " ", regex=False).str.replace("(no genres listed)", "", regex=False).str.lower()
    tags_series = movies["movieId"].map(tags_grouped).fillna("")
    # Repeat genres slightly so genre signal is present even when a movie has 500 tags
    combined_text = (genres_clean + " " + genres_clean + " " + tags_series).tolist()

    # Save test pairs
    test_u = test_df["user_idx"].to_numpy(dtype=np.int32)
    test_i = test_df["movie_idx"].to_numpy(dtype=np.int32)

    # Save everything to cache
    sparse.save_npz(CACHE_DIR / "train_matrix.npz", train_matrix)
    movies.to_parquet(CACHE_DIR / "movies.parquet", index=False)
    np.savez(
        CACHE_DIR / "arrays.npz",
        user_ids=unique_users,
        movie_ids=movies["movieId"].to_numpy(dtype=np.int32),
        train_pop=train_pop,
        is_head=is_head,
        is_tail=is_tail,
        test_u=test_u,
        test_i=test_i,
    )
    with open(CACHE_DIR / "tags_text.json", "w", encoding="utf-8") as f:
        json.dump(combined_text, f)
    print("Cached preprocessed dataset to cache/")


def load_dataset(force_rebuild: bool = False) -> DatasetBundle:
    required = [
        CACHE_DIR / "train_matrix.npz",
        CACHE_DIR / "movies.parquet",
        CACHE_DIR / "arrays.npz",
        CACHE_DIR / "tags_text.json",
    ]
    if force_rebuild or not all(p.exists() for p in required):
        _build_and_cache()

    train_matrix = sparse.load_npz(CACHE_DIR / "train_matrix.npz")
    movies = pd.read_parquet(CACHE_DIR / "movies.parquet")
    arr = np.load(CACHE_DIR / "arrays.npz")
    with open(CACHE_DIR / "tags_text.json", "r", encoding="utf-8") as f:
        tags_text = json.load(f)

    user_ids = arr["user_ids"]
    movie_ids = arr["movie_ids"]
    train_pop = arr["train_pop"]
    is_head = arr["is_head"]
    is_tail = arr["is_tail"]
    test_u = arr["test_u"]
    test_i = arr["test_i"]

    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
    movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(movie_ids)}

    # Group test_i by test_u (test_u is already sorted by user_idx)
    uniq_u, split_idx = np.unique(test_u, return_index=True)
    test_pos_items = np.split(test_i, split_idx[1:])

    return DatasetBundle(
        movies=movies,
        tags_text=tags_text,
        train_matrix=train_matrix,
        train_pop=train_pop,
        is_head=is_head,
        is_tail=is_tail,
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_id_to_idx=user_id_to_idx,
        movie_id_to_idx=movie_id_to_idx,
        test_user_idx=uniq_u,
        test_pos_items=test_pos_items,
    )

