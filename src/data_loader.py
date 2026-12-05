"""Loading, cleaning, labelling and splitting the DrugLib.com reviews."""

import pandas as pd

from src import config


class DrugReviewLoader:
    """Builds the labelled train/test sets from the two raw TSV files."""

    def __init__(self, train_path=config.TRAIN_FILE, test_path=config.TEST_FILE,
                 random_state=config.RANDOM_STATE):
        self.train_path = train_path
        self.test_path = test_path
        self.random_state = random_state

    def load_raw(self) -> pd.DataFrame:
        """Read both TSVs and combine them into one DataFrame."""
        raise NotImplementedError

    def build_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """Join benefitsReview, sideEffectsReview and commentsReview into one text column and clean it."""
        raise NotImplementedError

    def label(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label ratings 1-4 as 0 and 8-10 as 1, and drop 5-7."""
        raise NotImplementedError

    def sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep every negative and sample N_POSITIVE_SAMPLES positives."""
        raise NotImplementedError

    def split(self, df: pd.DataFrame):
        """Make a stratified 75/25 split. Returns X_train, X_test, y_train, y_test."""
        raise NotImplementedError

    def load(self):
        """Run the full pipeline and return the split."""
        raise NotImplementedError
