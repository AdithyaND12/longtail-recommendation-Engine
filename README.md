# Long-Tail Recommendation Engine

Hybrid long-tail recommender built on the **MovieLens 32M** dataset
(`ml-32m`): IPS-debiased Truncated SVD collaborative filtering + genre/tag
TF-IDF content similarity, with a tunable long-tail re-ranking term.

## Dataset

**MovieLens 32M (`ml-32m`)** from GroupLens Research, University of Minnesota.

The raw CSV files are **not** stored in this repository (`ratings.csv` is
~837 MB). Download them from
<https://grouplens.org/datasets/movielens/32m/> and place them in the repo root:

| File         | Description                              |
|--------------|------------------------------------------|
| `ratings.csv`  | 32,000,204 ratings from 200,948 users |
| `movies.csv`   | 87,585 movies with genres             |
| `tags.csv`     | 200,007 user-applied tags             |
| `links.csv`    | MovieLens ↔ IMDb/TMDb id mapping      |

`README.txt` and `checksums.txt` in this directory are the original
GroupLens dataset documentation.

## Layout

- `longtail_recommender.ipynb` — full training & evaluation notebook
- `src/` — config, data loading, models, evaluation
- `train_eval.py` — training/evaluation entry point
- `recommend.py` — CLI recommender (by userId or seed titles)
- `app.py` — Streamlit explorer
- `artifacts/` — trained factors (`ips_*`, `svd_*`), TF-IDF matrix, benchmark results
- `cache/` — preprocessed data cache
- `models_explanation.txt` — notes on the modelling approach

## Quick start

```bash
pip install -r requirements.txt   # pandas, numpy, scipy, scikit-learn, streamlit
python train_eval.py              # rebuild artifacts (needs the raw CSVs)
python recommend.py --user 42     # or --titles "Toy Story"
streamlit run app.py
```

Precomputed artifacts are committed, so `recommend.py` and `app.py` run
without retraining as long as the raw CSVs are present.
