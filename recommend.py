"""CLI for generating personalized Long-Tail recommendations for a userId or seed movie titles."""

from __future__ import annotations

import argparse
from typing import List

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ARTIFACTS_DIR
from src.data import DatasetBundle, load_dataset
from src.models import ContentTagRecommender, LongTailHybridRecommender, TruncatedSVDCF


def load_models(data: DatasetBundle, tail_weight: float = 0.45):
    ips_cf = TruncatedSVDCF()
    ips_cf.user_factors = np.load(ARTIFACTS_DIR / "ips_user_factors.npy")
    ips_cf.item_factors = np.load(ARTIFACTS_DIR / "ips_item_factors.npy")

    content_model = ContentTagRecommender()
    content_model.item_tfidf = sparse.load_npz(ARTIFACTS_DIR / "item_tfidf.npz")

    hybrid = LongTailHybridRecommender(
        cf_model=ips_cf,
        content_model=content_model,
        train_pop=data.train_pop,
        tail_weight=tail_weight,
    )
    return hybrid, content_model


def _select_calibrated_topk(scores: np.ndarray, is_tail: np.ndarray, top_k: int, min_tail_frac: float) -> np.ndarray:
    """Select top_k items ensuring at least ceil(top_k * min_tail_frac) come from the long tail."""
    n_tail_min = min(top_k, int(np.ceil(top_k * np.clip(min_tail_frac, 0.0, 1.0))))
    if n_tail_min == 0:
        top_idx = np.argpartition(-scores, kth=top_k - 1)[:top_k]
        return top_idx[np.argsort(-scores[top_idx])]

    tail_scores = np.where(is_tail, scores, -np.inf)
    tail_idx = np.argpartition(-tail_scores, kth=n_tail_min - 1)[:n_tail_min]
    tail_idx = tail_idx[np.argsort(-tail_scores[tail_idx])]

    rem = top_k - n_tail_min
    if rem == 0:
        return tail_idx

    masked_scores = scores.copy()
    masked_scores[tail_idx] = -np.inf
    rest_idx = np.argpartition(-masked_scores, kth=rem - 1)[:rem]
    combined = np.concatenate([tail_idx, rest_idx])
    return combined[np.argsort(-scores[combined])]


def recommend_for_user(
    data: DatasetBundle,
    hybrid: LongTailHybridRecommender,
    user_id: int,
    top_k: int = 10,
    min_tail_frac: float = 0.4,
) -> pd.DataFrame:
    if user_id not in data.user_id_to_idx:
        raise ValueError(f"userId {user_id} not found in dataset.")
    u_idx = data.user_id_to_idx[user_id]
    scores = hybrid.score_batch(np.array([u_idx], dtype=np.int32), data.train_matrix)[0]
    top_idx = _select_calibrated_topk(scores, data.is_tail, top_k=top_k, min_tail_frac=min_tail_frac)

    rows = []
    for rank, m_idx in enumerate(top_idx, start=1):
        m = data.movies.iloc[m_idx]
        rows.append(
            {
                "rank": rank,
                "movieId": int(m["movieId"]),
                "title": m["title"],
                "genres": m["genres"],
                "train_ratings": int(data.train_pop[m_idx]),
                "segment": "Head" if data.is_head[m_idx] else "Long-Tail",
                "score": round(float(scores[m_idx]), 4),
            }
        )
    return pd.DataFrame(rows)


def recommend_for_seeds(
    data: DatasetBundle,
    hybrid: LongTailHybridRecommender,
    content_model: ContentTagRecommender,
    seed_queries: List[str],
    top_k: int = 10,
) -> tuple[pd.DataFrame, List[str]]:
    seed_indices: List[int] = []
    matched_titles: List[str] = []
    titles_lower = data.movies["title"].str.lower()

    for q in seed_queries:
        matches = data.movies[titles_lower.str.contains(q.lower().strip(), regex=False)]
        if matches.empty:
            raise ValueError(f"No movie found matching '{q}'.")
        # Pick the most popular match if multiple
        best_idx = matches["movie_idx"].to_numpy()[np.argmax(data.train_pop[matches["movie_idx"].to_numpy()])]
        seed_indices.append(int(best_idx))
        matched_titles.append(str(data.movies.iloc[best_idx]["title"]))

    # Blend item-item CF (cosine in IPS factor space) + content/tag similarity
    item_f = hybrid.cf_model.item_factors
    norms = np.maximum(np.linalg.norm(item_f, axis=1, keepdims=True), 1e-8)
    item_f_norm = item_f / norms
    cf_profile = item_f_norm[seed_indices].mean(axis=0)
    cf_scores = item_f_norm @ cf_profile
    cf_scores[seed_indices] = -np.inf

    content_scores = content_model.score_from_seed_movies(seed_indices)

    # Normalize & combine with adaptive weighting + tail boost
    cf_z = np.clip((cf_scores - np.nanmean(np.where(np.isfinite(cf_scores), cf_scores, np.nan))) / (np.nanstd(np.where(np.isfinite(cf_scores), cf_scores, np.nan)) + 1e-6), -2.0, 6.0) + 2.0
    ct_z = np.clip((content_scores - np.nanmean(np.where(np.isfinite(content_scores), content_scores, np.nan))) / (np.nanstd(np.where(np.isfinite(content_scores), content_scores, np.nan)) + 1e-6), -2.0, 6.0) + 2.0

    rel = np.maximum(cf_z * hybrid.item_cf_alpha + ct_z * hybrid.item_content_alpha, 0.0)
    lam = hybrid.tail_weight
    scores = rel * ((1.0 - lam) + lam * (1.0 + hybrid.tail_boost_gamma * hybrid.tail_boost))
    scores[seed_indices] = -np.inf

    top_idx = np.argpartition(-scores, kth=top_k - 1)[:top_k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    rows = []
    for rank, m_idx in enumerate(top_idx, start=1):
        m = data.movies.iloc[m_idx]
        rows.append(
            {
                "rank": rank,
                "movieId": int(m["movieId"]),
                "title": m["title"],
                "genres": m["genres"],
                "train_ratings": int(data.train_pop[m_idx]),
                "segment": "Head" if data.is_head[m_idx] else "Long-Tail",
                "score": round(float(scores[m_idx]), 4),
            }
        )
    return pd.DataFrame(rows), matched_titles


def main() -> None:
    parser = argparse.ArgumentParser(description="MovieLens 32M Long-Tail Recommender CLI")
    parser.add_argument("--user-id", type=int, default=None, help="Existing MovieLens userId")
    parser.add_argument("--seeds", nargs="+", default=None, help="Seed movie title substrings, e.g. 'Inception' 'Primer'")
    parser.add_argument("--tail-weight", type=float, default=0.45, help="Long-tail boost weight in [0.0, 1.0]")
    parser.add_argument("--min-tail-frac", type=float, default=0.4, help="Minimum fraction of Long-Tail items in top-K (for --user-id)")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    args = parser.parse_args()

    if args.user_id is None and not args.seeds:
        parser.error("Provide either --user-id or --seeds.")

    data = load_dataset()
    hybrid, content_model = load_models(data, tail_weight=args.tail_weight)

    if args.user_id is not None:
        df = recommend_for_user(data, hybrid, args.user_id, top_k=args.top_k, min_tail_frac=args.min_tail_frac)
        print(f"\nTop-{args.top_k} Long-Tail Recommendations for userId={args.user_id} (tail_weight={args.tail_weight}):")
        print(df.to_string(index=False))
    else:
        df, matched = recommend_for_seeds(data, hybrid, content_model, args.seeds, top_k=args.top_k)
        print(f"\nMatched seeds: {', '.join(matched)}")
        print(f"Top-{args.top_k} Long-Tail Recommendations (tail_weight={args.tail_weight}):")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

