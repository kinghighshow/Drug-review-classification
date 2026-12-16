"""Shared settings used across the project."""

from pathlib import Path

# Reproducibility
RANDOM_STATE = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
TRAIN_FILE = DATA_DIR / "drugLibTrain_raw.tsv"
TEST_FILE = DATA_DIR / "drugLibTest_raw.tsv"

# Data
TEXT_COLUMNS = ["benefitsReview", "sideEffectsReview", "commentsReview"]
NEGATIVE_MAX_RATING = 4   # ratings 1-4  -> label 0
POSITIVE_MIN_RATING = 8   # ratings 8-10 -> label 1 (5-7 dropped)
N_POSITIVE_SAMPLES = 1000  # all unique negatives (897 after dedupe) are kept
TEST_SIZE = 0.25

# TF-IDF
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
SUBLINEAR_TF = True

# Dimensionality reduction
N_COMPONENTS = 100
