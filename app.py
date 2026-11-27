"""Interactive Streamlit Explorer for the MovieLens 32M Long-Tail Recommendation System."""

import numpy as np
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR
from src.data import load_dataset
from recommend import load_models, recommend_for_seeds, recommend_for_user


st.set_page_config(page_title="MovieLens 32M Long-Tail Recommender", layout="wide")
st.title("MovieLens 32M — Long-Tail Recommendation System")
st.caption("Hybrid IPS-Debiased Collaborative Filtering + Genre/Tag TF-IDF + Tunable Long-Tail Re-ranking")


@st.cache_resource
def get_resources():
    data = load_dataset()
    hybrid, content_model = load_models(data, tail_weight=0.45)
    return data, hybrid, content_model


data, hybrid, content_model = get_resources()

with st.sidebar:
    st.header("Long-Tail Controls")
    tail_weight = st.slider(
        "Long-Tail Exploration (λ)",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05,
        help="0.0 = pure relevance (more popular movies), 1.0 = strong long-tail discovery",
    )
    min_tail_frac = st.slider(
        "Minimum Long-Tail Share (User Mode)",
        min_value=0.0,
        max_value=1.0,
        value=0.40,
        step=0.10,
        help="Guarantees at least this fraction of recommendations come from the long tail",
    )
    top_k = st.slider("Top-K Recommendations", min_value=5, max_value=30, value=12, step=1)
    mode = st.radio("Input Mode", ["Seed Movies (Cold-Start)", "Existing User ID"])

hybrid.tail_weight = tail_weight

if mode == "Existing User ID":
    sample_users = data.user_ids[:500].tolist()
    user_id = st.number_input("Enter MovieLens userId", min_value=1, max_value=int(data.user_ids.max()), value=int(sample_users[0]))
    if st.button("Generate Recommendations", type="primary"):
        try:
            u_idx = data.user_id_to_idx[int(user_id)]
            hist_items = data.train_matrix[u_idx].indices
            hist_vals = data.train_matrix[u_idx].data
            top_hist = hist_items[np.argsort(-hist_vals)[:8]]
            st.subheader("User's Top-Rated History (Sample)")
            hist_df = data.movies.iloc[top_hist][["movieId", "title", "genres"]].copy()
            hist_df["train_ratings"] = data.train_pop[top_hist]
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            recs = recommend_for_user(data, hybrid, int(user_id), top_k=top_k, min_tail_frac=min_tail_frac)
            st.subheader(f"Top-{top_k} Recommendations (λ = {tail_weight:.2f})")
            st.dataframe(recs, use_container_width=True, hide_index=True)
        except ValueError as e:
            st.error(str(e))
else:
    seeds_input = st.text_input("Enter comma-separated movie titles", value="Inception, Primer, Moon (2009)")
    if st.button("Discover Long-Tail Movies", type="primary"):
        queries = [q.strip() for q in seeds_input.split(",") if q.strip()]
        try:
            recs, matched = recommend_for_seeds(data, hybrid, content_model, queries, top_k=top_k)
            st.info(f"Matched seeds: **{', '.join(matched)}**")
            st.subheader(f"Top-{top_k} Recommendations (λ = {tail_weight:.2f})")
            st.dataframe(recs, use_container_width=True, hide_index=True)
        except ValueError as e:
            st.error(str(e))

bench_path = ARTIFACTS_DIR / "benchmark_results.csv"
if bench_path.exists():
    with st.expander("Offline Benchmark Results (3,000 Held-Out Users, K=10)"):
        st.dataframe(pd.read_csv(bench_path), use_container_width=True, hide_index=True)

