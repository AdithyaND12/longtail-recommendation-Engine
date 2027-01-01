"""Evaluation metrics for both recommendation accuracy and long-tail diversity/novelty."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy import sparse

from src.ranking import select_topk
from src.data import DatasetBundle


def gini_coefficient(counts: np.ndarray) -> float:
    """Compute Gini index of recommendation frequency across all items (0=uniform, 1=concentrated)."""
    arr = np.sort(counts.astype(np.float64))
    n = len(arr)
    total = arr.sum()
    if total == 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * total) - (n + 1.0) / n)


def evaluate_model(
    model,
    data: DatasetBundle,
    k: int = 10,
    max_eval_users: int = 3000,
    batch_size: int = 256,
    seed: int = 42,
    min_tail_frac: float = 0.0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n_test = len(data.test_user_idx)
    if max_eval_users < n_test:
        sel = np.sort(rng.choice(n_test, size=max_eval_users, replace=False))
    else:
        sel = np.arange(n_test)

    eval_users = data.test_user_idx[sel]
    eval_gt = [data.test_pos_items[i] for i in sel]

    n_movies = len(data.movie_ids)
    rec_counts = np.zeros(n_movies, dtype=np.int64)

    total_recall = 0.0
    total_ndcg = 0.0
    tail_recall_sum = 0.0
    tail_eval_users = 0
    tail_rec_frac_sum = 0.0
    novelty_sum = 0.0

    total_train_interactions = float(max(data.train_pop.sum(), 1))
    # Self-information novelty per item: -log2(p(i))
    item_novelty = -np.log2((data.train_pop.astype(np.float64) + 1.0) / (total_train_interactions + n_movies))

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    for start in range(0, len(eval_users), batch_size):
        end = min(start + batch_size, len(eval_users))
        b_users = eval_users[start:end]
        scores = model.score_batch(b_users, data.train_matrix)

        for row_idx, user in enumerate(b_users):
            recs = select_topk(scores[row_idx], data.is_tail, data.seen_matrix[user].indices,
                               k, min_tail_frac)
            gt = eval_gt[start + row_idx]
            gt_set = set(gt.tolist())

            hits = [1.0 if item in gt_set else 0.0 for item in recs]
            n_hits = sum(hits)
            total_recall += n_hits / len(gt_set)

            dcg = sum(h * d for h, d in zip(hits, discounts))
            idcg = sum(discounts[: min(len(gt_set), k)])
            total_ndcg += dcg / idcg if idcg > 0 else 0.0

            # Tail-specific recall
            tail_gt = [item for item in gt if data.is_tail[item]]
            if tail_gt:
                tail_gt_set = set(tail_gt)
                tail_hits = sum(1 for item in recs if item in tail_gt_set)
                tail_recall_sum += tail_hits / len(tail_gt_set)
                tail_eval_users += 1

            # Long-tail exposure & novelty
            tail_rec_frac_sum += (float(data.is_tail[recs].mean()) if recs.size else 0.0)
            novelty_sum += (float(item_novelty[recs].mean()) if recs.size else 0.0)
            np.add.at(rec_counts, recs, 1)

    n_eval = len(eval_users)
    if not n_eval:
        raise ValueError("No eligible users with future positives for evaluation.")
    catalog_cov = float((rec_counts > 0).sum() / n_movies)
    tail_cov = float((rec_counts[data.is_tail] > 0).sum() / max(data.is_tail.sum(), 1))

    return {
        "model": model.name,
        "min_tail_frac": min_tail_frac,
        "eval_users": n_eval,
        f"Recall@{k}": total_recall / n_eval,
        f"NDCG@{k}": total_ndcg / n_eval,
        f"TailRecall@{k}": tail_recall_sum / max(tail_eval_users, 1),
        f"Tail%@{k}": tail_rec_frac_sum / n_eval,
        f"CatalogCov@{k}": catalog_cov,
        f"TailCov@{k}": tail_cov,
        f"Novelty@{k}": novelty_sum / n_eval,
        f"Gini@{k}": gini_coefficient(rec_counts),
    }

