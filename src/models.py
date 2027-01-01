"""Recommendation models: Popularity, TruncatedSVD CF, IPS-Debiased CF, Content/Tag TF-IDF, and Long-Tail Hybrid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import IPS_ALPHA, RANDOM_SEED, SVD_COMPONENTS


class PopularityRecommender:
    name = "Popularity"

    def __init__(self) -> None:
        self.pop_scores: Optional[np.ndarray] = None

    def fit(self, train_matrix: sparse.csr_matrix, train_pop: np.ndarray, **kwargs) -> "PopularityRecommender":
        self.pop_scores = train_pop.astype(np.float32)
        return self

    def score_batch(self, user_indices: np.ndarray, train_matrix: sparse.csr_matrix) -> np.ndarray:
        assert self.pop_scores is not None
        scores = np.broadcast_to(self.pop_scores, (len(user_indices), len(self.pop_scores))).copy()
        _mask_seen(scores, user_indices, train_matrix)
        return scores


class TruncatedSVDCF:
    name = "SVD-CF"

    def __init__(self, n_components: int = SVD_COMPONENTS, ips_alpha: float = 0.0, normalize_items: bool = False) -> None:
        self.n_components = n_components
        self.ips_alpha = ips_alpha
        self.normalize_items = normalize_items
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        if ips_alpha > 0:
            self.name = f"IPS-SVD (alpha={ips_alpha})"

    def fit(self, train_matrix: sparse.csr_matrix, train_pop: np.ndarray, **kwargs) -> "TruncatedSVDCF":
        # Row-normalize so heavy users don't dominate SVD
        mat = normalize(train_matrix, norm="l2", axis=1, copy=True)

        if self.ips_alpha > 0.0:
            # Inverse propensity weighting on columns
            prop = (train_pop.astype(np.float32) + 10.0) ** (-self.ips_alpha)
            # Scale so median weight is ~1.0
            prop = prop / np.median(prop[train_pop > 0])
            mat = mat.multiply(prop).tocsr()

        svd = TruncatedSVD(n_components=self.n_components, n_iter=5, random_state=RANDOM_SEED)
        user_factors = svd.fit_transform(mat).astype(np.float32)
        # fit_transform already includes singular-value scaling.
        item_factors = svd.components_.T.astype(np.float32)

        if self.normalize_items:
            norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            # Mild norm dampening (power 0.5) preserves some confidence while curbing head norm inflation
            item_factors = item_factors / np.sqrt(norms)

        self.user_factors = user_factors
        self.item_factors = item_factors
        return self

    def score_batch(self, user_indices: np.ndarray, train_matrix: sparse.csr_matrix) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        scores = self.user_factors[user_indices] @ self.item_factors.T
        _mask_seen(scores, user_indices, train_matrix)
        return scores


class ContentTagRecommender:
    name = "Content-Tag"

    def __init__(self, max_features: int = 40000) -> None:
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
            ngram_range=(1, 2),
            dtype=np.float32,
        )
        self.item_tfidf: Optional[sparse.csr_matrix] = None

    def fit(self, tags_text: list[str], **kwargs) -> "ContentTagRecommender":
        tfidf = self.vectorizer.fit_transform(tags_text)
        self.item_tfidf = normalize(tfidf, norm="l2", axis=1, copy=False).tocsr()
        return self

    def score_batch(self, user_indices: np.ndarray, train_matrix: sparse.csr_matrix) -> np.ndarray:
        assert self.item_tfidf is not None
        user_hist = normalize(train_matrix[user_indices], norm="l1", axis=1, copy=True)
        user_profiles = user_hist @ self.item_tfidf
        scores = (user_profiles @ self.item_tfidf.T).toarray().astype(np.float32)
        _mask_seen(scores, user_indices, train_matrix)
        return scores

    def score_from_seed_movies(self, movie_indices: list[int], weights: Optional[list[float]] = None) -> np.ndarray:
        assert self.item_tfidf is not None
        if weights is None:
            w = np.ones(len(movie_indices), dtype=np.float32)
        else:
            w = np.asarray(weights, dtype=np.float32)
        w = w / np.maximum(w.sum(), 1e-8)
        profile = sparse.csr_matrix(w) @ self.item_tfidf[movie_indices]
        profile = normalize(profile, norm="l2", axis=1)
        scores = (profile @ self.item_tfidf.T).toarray().ravel().astype(np.float32)
        scores[movie_indices] = -np.inf
        return scores


class LongTailHybridRecommender:
    """
    Hybrid Long-Tail Recommender combining:
      1. IPS-Debiased Collaborative Filtering (captures latent taste without head domination)
      2. TF-IDF Genre + Community Tag Content Similarity (strong on sparse/tail items)
      3. Adaptive popularity gating (tail items lean more on content; head/torso lean on CF)
      4. Tunable relevance-gated tail boost (tail_weight in [0, 1])
    """

    def __init__(
        self,
        cf_model: TruncatedSVDCF,
        content_model: ContentTagRecommender,
        train_pop: np.ndarray,
        tail_weight: float = 0.45,
        content_base_weight: float = 0.10,
        tail_boost_gamma: float = 2.0,
    ) -> None:
        self.cf_model = cf_model
        self.content_model = content_model
        self.train_pop = train_pop.astype(np.float32)
        self.tail_weight = tail_weight
        self.content_base_weight = content_base_weight
        self.tail_boost_gamma = tail_boost_gamma
        self.name = f"LongTail-Hybrid (lam={tail_weight:.2f})"

        # Precompute adaptive content vs CF blend per item:
        # Items with < 20 ratings lean more on content/tag similarity
        pop_conf = np.log1p(self.train_pop) / np.log1p(20.0)
        pop_conf = np.clip(pop_conf, 0.0, 1.0)
        self.item_content_alpha = (1.0 - pop_conf) * 0.45 + pop_conf * content_base_weight
        self.item_cf_alpha = 1.0 - self.item_content_alpha

        # Smooth tail boost in [0, 1]: 0 for most popular movie, 1 for 0-rating movie
        max_log_pop = float(np.log1p(self.train_pop.max()))
        self.tail_boost = (max_log_pop - np.log1p(self.train_pop)) / max(max_log_pop, 1e-8)

    def score_batch(self, user_indices: np.ndarray, train_matrix: sparse.csr_matrix,
                    tail_weight: Optional[float] = None) -> np.ndarray:
        cf_scores = self.cf_model.score_batch(user_indices, train_matrix)
        content_scores = self.content_model.score_batch(user_indices, train_matrix)

        # Normalize per-user positive scores (ignoring -inf masked entries) to comparable scales
        cf_norm = _row_zscore_positive(cf_scores)
        content_norm = _row_zscore_positive(content_scores)

        # Adaptive CF + Content relevance
        rel = cf_norm * self.item_cf_alpha[None, :] + content_norm * self.item_content_alpha[None, :]

        # Shift relevance to non-negative before multiplicative tail gating so irrelevant items stay low
        rel_pos = np.maximum(rel, 0.0)

        weight = self.tail_weight if tail_weight is None else tail_weight
        if weight > 0.0:
            multiplier = (1.0 - weight) + weight * (1.0 + self.tail_boost_gamma * self.tail_boost[None, :])
            scores = rel_pos * multiplier
        else:
            scores = rel_pos

        _mask_seen(scores, user_indices, train_matrix)
        return scores


def _mask_seen(scores: np.ndarray, user_indices: np.ndarray, train_matrix: sparse.csr_matrix) -> None:
    sub = train_matrix[user_indices]
    rows, cols = sub.nonzero()
    scores[rows, cols] = -np.inf


def _row_zscore_positive(mat: np.ndarray) -> np.ndarray:
    """Z-score each row over finite entries, keeping positive relevance without truncating top ranks."""
    valid = np.isfinite(mat)
    safe = np.where(valid, mat, 0.0)
    counts = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    mean = safe.sum(axis=1, keepdims=True) / counts
    diff = np.where(valid, safe - mean, 0.0)
    std = np.sqrt((diff * diff).sum(axis=1, keepdims=True) / counts)
    std = np.maximum(std, 1e-6)
    z = (safe - mean) / std
    z = np.maximum(z, 0.0)
    return np.where(valid, z, -np.inf).astype(np.float32)

