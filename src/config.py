"""Configuration and constants for the MovieLens 32M Long-Tail Recommender."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

RATINGS_CSV = ROOT_DIR / "ratings.csv"
MOVIES_CSV = ROOT_DIR / "movies.csv"
TAGS_CSV = ROOT_DIR / "tags.csv"
LINKS_CSV = ROOT_DIR / "links.csv"

# Rating threshold for positive feedback
POS_RATING_THRESHOLD = 3.5

# Historical snapshot and future positives per eligible user
TRAIN_CUTOFF_UTC = "2020-01-01"
TEST_HOLDOUT_K = 2
MIN_USER_POS_FOR_SPLIT = 5

# Head vs Tail segmentation:
# Head = top movies accounting for HEAD_CUM_SHARE of training interactions (~3% of catalog, 80% of ratings)
# Torso/Tail = remaining ~97% of movies
HEAD_CUM_SHARE = 0.80

# Model defaults
SVD_COMPONENTS = 64
IPS_ALPHA = 0.35
RANDOM_SEED = 42

