"""Feature extraction: TF-IDF plus TruncatedSVD and PCA reductions."""

from src import config


class FeatureBuilder:
    """Fits the vectoriser and reducers on the training data only, then transforms both splits."""

    def __init__(self, max_features=config.MAX_FEATURES, ngram_range=config.NGRAM_RANGE,
                 min_df=config.MIN_DF, n_components=config.N_COMPONENTS,
                 random_state=config.RANDOM_STATE):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.n_components = n_components
        self.random_state = random_state

    def fit_tfidf(self, X_train, X_test):
        """Fit TF-IDF on the training text. Returns sparse train and test matrices."""
        raise NotImplementedError

    def fit_svd(self, X_train_tfidf, X_test_tfidf):
        """Apply TruncatedSVD to the sparse TF-IDF matrices."""
        raise NotImplementedError

    def fit_pca(self, X_train_tfidf, X_test_tfidf):
        """Convert to dense, apply StandardScaler, then PCA."""
        raise NotImplementedError
