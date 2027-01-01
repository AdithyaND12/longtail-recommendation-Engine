"""Train all models, save artifacts for fast inference, and run long-tail benchmark evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ARTIFACTS_DIR, IPS_ALPHA, SVD_COMPONENTS
from src.data import load_dataset
from recommend import validate_snapshot
from src.evaluate import evaluate_model
from src.models import (
    ContentTagRecommender,
    LongTailHybridRecommender,
    PopularityRecommender,
    TruncatedSVDCF,
)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rebuild-cache", action="store_true", help="Rebuild the snapshot from raw CSVs before training")
    mode.add_argument("--eval-only", action="store_true", help="Load saved artifacts instead of refitting")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Loading preprocessed dataset...")
    data = load_dataset(force_rebuild=args.rebuild_cache)
    print(
        f"Loaded in {time.time() - t0:.1f}s | Users: {len(data.user_ids):,} | "
        f"Movies: {len(data.movie_ids):,} | Train nnz: {data.train_matrix.nnz:,} | "
        f"Head: {data.is_head.sum():,} | Tail: {data.is_tail.sum():,}"
    )

    # 1. Popularity baseline
    pop_model = PopularityRecommender().fit(data.train_matrix, data.train_pop)

    if args.eval_only:
        validate_snapshot(data)
        print("\nLoading saved model artifacts from artifacts/...")
        svd_cf = TruncatedSVDCF(n_components=SVD_COMPONENTS, ips_alpha=0.0, normalize_items=False)
        svd_cf.user_factors = np.load(ARTIFACTS_DIR / "svd_user_factors.npy")
        svd_cf.item_factors = np.load(ARTIFACTS_DIR / "svd_item_factors.npy")

        ips_cf = TruncatedSVDCF(n_components=SVD_COMPONENTS, ips_alpha=IPS_ALPHA, normalize_items=True)
        ips_cf.user_factors = np.load(ARTIFACTS_DIR / "ips_user_factors.npy")
        ips_cf.item_factors = np.load(ARTIFACTS_DIR / "ips_item_factors.npy")

        content_model = ContentTagRecommender(max_features=40000)
        content_model.item_tfidf = sparse.load_npz(ARTIFACTS_DIR / "item_tfidf.npz")
    else:
        # 2. Standard SVD CF baseline
        t1 = time.time()
        print(f"\nFitting Standard SVD-CF (k={SVD_COMPONENTS})...")
        svd_cf = TruncatedSVDCF(n_components=SVD_COMPONENTS, ips_alpha=0.0, normalize_items=False).fit(
            data.train_matrix, data.train_pop
        )
        print(f"Fitted Standard SVD-CF in {time.time() - t1:.1f}s")

        # 3. IPS-Debiased SVD CF
        t1 = time.time()
        print(f"Fitting IPS-Debiased SVD-CF (k={SVD_COMPONENTS}, alpha={IPS_ALPHA})...")
        ips_cf = TruncatedSVDCF(n_components=SVD_COMPONENTS, ips_alpha=IPS_ALPHA, normalize_items=True).fit(
            data.train_matrix, data.train_pop
        )
        print(f"Fitted IPS-Debiased SVD-CF in {time.time() - t1:.1f}s")

        # 4. Content/Tag TF-IDF Recommender
        t1 = time.time()
        print("Fitting Content-Tag TF-IDF model...")
        content_model = ContentTagRecommender(max_features=40000).fit(data.tags_text)
        print(f"Fitted Content-Tag model in {time.time() - t1:.1f}s")

        # Save trained artifacts for CLI & Streamlit app
        print("\nSaving model artifacts to artifacts/...")
        (ARTIFACTS_DIR / "snapshot.txt").unlink(missing_ok=True)
        np.save(ARTIFACTS_DIR / "ips_user_factors.npy", ips_cf.user_factors)
        np.save(ARTIFACTS_DIR / "ips_item_factors.npy", ips_cf.item_factors)
        np.save(ARTIFACTS_DIR / "svd_user_factors.npy", svd_cf.user_factors)
        np.save(ARTIFACTS_DIR / "svd_item_factors.npy", svd_cf.item_factors)
        sparse.save_npz(ARTIFACTS_DIR / "item_tfidf.npz", content_model.item_tfidf)

        (ARTIFACTS_DIR / "snapshot.txt").write_text(data.snapshot_id)

    # 5. Evaluate models across the accuracy <-> long-tail spectrum
    models = [
        pop_model,
        svd_cf,
        ips_cf,
        content_model,
        LongTailHybridRecommender(ips_cf, content_model, data.train_pop, tail_weight=0.00),
        LongTailHybridRecommender(ips_cf, content_model, data.train_pop, tail_weight=0.35),
        LongTailHybridRecommender(ips_cf, content_model, data.train_pop, tail_weight=0.55),
        LongTailHybridRecommender(ips_cf, content_model, data.train_pop, tail_weight=0.75),
    ]

    default = LongTailHybridRecommender(ips_cf, content_model, data.train_pop, tail_weight=0.45)
    policies = [(model, 0.0) for model in models] + [(default, 0.0), (default, 0.4)]
    print("\nEvaluating ranking policies (K=10)...")
    results = []
    for m, quota in policies:
        t_eval = time.time()
        res = evaluate_model(m, data, k=10, max_eval_users=3000, batch_size=32, min_tail_frac=quota)
        res["time_s"] = round(time.time() - t_eval, 1)
        results.append(res)
        print(
            f"  {res['model']:30s} | Recall@10={res['Recall@10']:.4f} | "
            f"TailRecall@10={res['TailRecall@10']:.4f} | Tail%@10={res['Tail%@10']*100:5.1f}% | "
            f"CatCov={res['CatalogCov@10']*100:5.2f}% | Gini={res['Gini@10']:.4f}"
        )

    df_res = pd.DataFrame(results)
    df_res.to_csv(ARTIFACTS_DIR / "benchmark_results.csv", index=False)
    print(f"\nSaved benchmark results to {ARTIFACTS_DIR / 'benchmark_results.csv'}")


if __name__ == "__main__":
    main()

