"""Offline MovieLens discovery demo."""
from html import escape

import pandas as pd
import streamlit as st

from recommend import load_models, recommend_for_seed_ids, recommend_for_user
from src.config import ARTIFACTS_DIR, TRAIN_CUTOFF_UTC
from src.data import load_dataset


st.set_page_config(page_title="Movie discovery · MovieLens", layout="centered")
st.html("""
<style>
.stMainBlockContainer {max-width: 58rem; padding-top: 3.8rem;}
.stApp h1, .stApp h2 {font-family: Georgia, serif; font-weight: 500;}
.mast {color:#f1b75d; letter-spacing:.14em; text-transform:uppercase;
       font: bold .83rem/2 sans-serif; border-bottom:2px solid #ba8947;}
.picks {padding:0; list-style:none;}
.picks li {display:grid; grid-template-columns:2rem 1fr auto; gap:.8rem;
           align-items:baseline; padding:1rem 0; border-top:1px solid #554e42;}
.picks strong {font: bold 1.18rem Georgia, serif;}
.picks small {display:block; color:#d0c8ba; margin-top:.25rem;}
.rank {color:#d0c8ba; font-variant-numeric:tabular-nums;}
.tag {font-size:.875rem; color:#e2ddd4;}
.tail {color:#f1b75d;}
.compare {display:grid; grid-template-columns:1fr 1fr; gap:1rem;}
.policy {background:#272420; padding:1rem; border-top:2px solid #bc945d;}
.policy strong {display:block; color:#f1b75d; font:2rem Georgia,serif;}
.policy p {margin-bottom:.75rem;}
.stApp :focus-visible {outline:3px solid #ffcd7f !important; outline-offset:2px;}
@media(max-width:600px){
 .compare {grid-template-columns:1fr;}
 .picks li {grid-template-columns:1.5rem 1fr; gap:.3rem .5rem;}
 .tag {grid-column:2;}
}
</style>
""")
st.html('<div class="mast">MovieLens &nbsp;/&nbsp; 32M ratings</div>')
view = st.radio("View", ["Discover", "Benchmark"], horizontal=True, label_visibility="collapsed")

METRICS = {
    "Recall@10": ("Overall recall", "The average share of a viewer’s held-out liked movies found in their ten picks."),
    "TailRecall@10": ("Tail recall", "Among viewers with held-out long-tail likes, the average share of those likes found in their ten picks."),
    "Tail%@10": ("Tail exposure", "The average share of a viewer’s ten picks that are long-tail movies."),
}


def benchmark():
    st.title("Benchmark")
    st.subheader("What happens when we reserve four of ten recommendations for long-tail movies?")
    path = ARTIFACTS_DIR / "benchmark_results.csv"
    if not path.exists():
        st.info("Run python train_eval.py to generate the offline benchmark.")
        return
    frame = pd.read_csv(path)
    policies = frame[frame.model == "LongTail-Hybrid (lam=0.45)"].set_index("min_tail_frac")
    if all(quota in policies.index for quota in (0.0, 0.4)):
        st.caption(f"{int(policies.loc[0., 'eval_users']):,} evaluation users · Training history before "
                   f"{TRAIN_CUTOFF_UTC} UTC · Exploration weight 0.45")
        cards = []
        for quota, label in [(0., "No reserved places"), (0.4, "Four places reserved")]:
            values = "".join(f"<p>{name}<strong>{policies.loc[quota, col]:.2%}</strong></p>"
                             for col, (name, _) in METRICS.items())
            cards.append(f'<section class="policy"><h3>{label}</h3>{values}</section>')
        st.html('<div class="compare">' + "".join(cards) + "</div>")
        for name, definition in METRICS.values():
            st.markdown(f"**{name}** — {definition}")
    else:
        st.warning("The saved benchmark is missing a default hybrid policy.")
    with st.expander("Full model comparison"):
        st.dataframe(frame, hide_index=True)


@st.cache_resource
def resources():
    data = load_dataset()
    hybrid, content = load_models(data)
    titles = data.movies.title
    labels = dict(zip(data.movie_ids, titles.where(~titles.duplicated(False),
                  titles + " · ID " + data.movies.movieId.astype(str))))
    return data, hybrid, content, labels


def show_picks(rows, settings):
    st.header("Your recommendations")
    st.caption(settings)
    tail_count = sum(rows.segment == "Long-Tail") if len(rows) else 0
    st.markdown(f"**{tail_count} of {len(rows)} picks are long-tail movies.**")
    items = []
    for row in rows.itertuples():
        tail = row.segment == "Long-Tail"
        items.append(f'<li><span class="rank">{row.rank:02}</span><div><strong>{escape(row.title)}</strong>'
                     f'<small>{escape(row.genres.replace("|", " · "))}</small></div>'
                     f'<span class="tag {"tail" if tail else ""}">{"Long tail" if tail else "Popular"}</span></li>')
    st.html('<ol class="picks">' + "".join(items) + "</ol>")
    with st.expander("Scores and training counts"):
        st.dataframe(rows, hide_index=True)


def discover():
    data, hybrid, content, labels = resources()
    st.title("Discover movies")
    st.write("Find a film you might have missed. Long-tail movies received fewer ratings in the training catalog.")
    modes = ["Movies you like", "Existing user"]
    mode = st.radio("Recommend from", modes, index=modes.index(st.session_state.get("last_mode", modes[0])),
                    horizontal=True, key="input_mode")
    st.session_state.last_mode = mode
    by_user = mode == "Existing user"
    saved_key = f"submitted_{mode}"
    previous = st.session_state.get(saved_key, {})
    with st.expander("Adjust recommendations"):
        weight = st.slider("Exploration weight", 0., 1., previous.get("weight", .45), .05, key=f"weight_{mode}",
                           help="Higher values give less frequently rated movies a larger score boost.")
        count = st.slider("Number of picks", 5, 30, previous.get("count", 12), key=f"count_{mode}")
        quota = (st.slider("Minimum long-tail share", 0., 1., previous.get("quota", .4), .1, key="quota")
                 if by_user else 0.)
    if by_user:
        user = st.number_input("MovieLens user ID", key="user_id", min_value=1, value=previous.get("user", int(data.user_ids[0])))
    else:
        seeds = st.multiselect("Movies you like", labels.keys(), default=previous.get("seeds", [79132, 8914, 68237]),
                               key="seed_picker", format_func=labels.__getitem__, placeholder="Search movie titles")
    submit = st.button("Find recommendations", type="primary")
    if submit or (not previous and not by_user):
        try:
            if by_user:
                rows = recommend_for_user(data, hybrid, user, count, quota, weight)
                source = f"User {user} · Minimum long-tail share {quota:.0%}"
            else:
                rows = recommend_for_seed_ids(data, hybrid, content, seeds, count, weight)
                source = " / ".join(labels[seed] for seed in seeds)
            st.session_state[saved_key] = dict(rows=rows, settings=f"{source} · Exploration {weight:.2f} · {count} requested",
                                               weight=weight, count=count, quota=quota,
                                               user=user if by_user else None, seeds=None if by_user else seeds)
        except ValueError as exc:
            st.error(str(exc))
    result = st.session_state.get(saved_key)
    if result is not None:
        show_picks(result["rows"], result["settings"])
        if by_user:
            with st.expander(f"Top-rated history for user {result['user']}"):
                history = data.train_matrix[data.user_id_to_idx[result["user"]]]
                order = (-history.data).argsort()[:8]
                movies = data.movies.iloc[history.indices[order]][["title", "genres"]].copy()
                movies["rating"] = history.data[order] + 2.5
                st.dataframe(movies, hide_index=True)


if view == "Discover":
    discover()
else:
    benchmark()
