"""Feature extraction: TF-IDF plus TruncatedSVD and PCA reductions."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src import config

# Negation words are kept as features. scikit-learn's default English stopword
# list removes them, which would turn "did not help" into "did help" and make a
# negative review look positive. Keeping them lets bigrams such as "not help"
# and "no side" reach the model.
NEGATION_WORDS = frozenset({
    "no", "not", "nor", "never", "none", "nothing",
    "nobody", "neither", "nowhere", "cannot", "without",
})

# Context words that scikit-learn's list also removes but that carry meaning in
# drug reviews: "side" (side effects), "very" and "too" (intensity, e.g. "too
# much", "very well") and "against". The team decided to keep them as features.
CONTEXT_WORDS = frozenset({"side", "very", "too", "against"})

# Stopword list used by TF-IDF: scikit-learn's English list minus the negations
# and the context words above.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATION_WORDS - CONTEXT_WORDS)


class FeatureBuilder:
    """Fits the vectoriser and reducers on the training data only, then transforms both splits."""

    def __init__(self, max_features=config.MAX_FEATURES, ngram_range=config.NGRAM_RANGE,
                 min_df=config.MIN_DF, sublinear_tf=config.SUBLINEAR_TF,
                 stop_words=STOP_WORDS, n_components=config.N_COMPONENTS,
                 random_state=config.RANDOM_STATE):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = None  # set by fit_tfidf; reused to transform new reviews (live demo)

    def fit_tfidf(self, X_train, X_test):
        """Fit TF-IDF on the training text only, then transform both splits.

        Uses unigrams and bigrams, min_df, sublinear tf and STOP_WORDS (negations kept).
        Returns the sparse train and test matrices and keeps the fitted vectorizer in
        self.vectorizer.
        """
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            stop_words=self.stop_words,
        )
        X_train_tfidf = self.vectorizer.fit_transform(X_train)  # learns vocabulary + IDF from train only
        X_test_tfidf = self.vectorizer.transform(X_test)        # reuses them, so nothing leaks from test
        return X_train_tfidf, X_test_tfidf

    def fit_svd(self, X_train_tfidf, X_test_tfidf):
        self._check_rank(X_train_tfidf)
        self.svd = TruncatedSVD(n_components=self.n_components, n_iter=7,
                               random_state=self.random_state)
        train = self.svd.fit_transform(X_train_tfidf)
        return train, self.svd.transform(X_test_tfidf)

    def fit_pca(self, X_train_tfidf, X_test_tfidf):
        self._check_rank(X_train_tfidf)
        self.scaler = StandardScaler()
        train = self.scaler.fit_transform(self._dense(X_train_tfidf))
        test = self.scaler.transform(self._dense(X_test_tfidf))
        self.pca = PCA(n_components=self.n_components, svd_solver='randomized',
                       iterated_power=7, random_state=self.random_state)
        return self.pca.fit_transform(train), self.pca.transform(test)

    def _check_rank(self, X):
        if not 1 <= self.n_components < min(X.shape):
            raise ValueError(f'n_components must be between 1 and {min(X.shape)-1}; got {self.n_components}')


    @staticmethod
    def _dense(X):
        # Dense PCA is deliberate for this small project, but not unbounded corpora.
        if X.shape[0] * X.shape[1] * 8 > 1_000_000_000:
            raise MemoryError('Dense matrix exceeds 1 GB; reduce data/features or use SVD.')
        return X.toarray() if sparse.issparse(X) else np.asarray(X)


    def transform_svd(self, texts):
        return self.svd.transform(self.vectorizer.transform(texts))


    def transform_pca(self, texts):
        return self.pca.transform(self.scaler.transform(self._dense(self.vectorizer.transform(texts))))


    def svd_terms(self, n_components=10, n_terms=8):
        terms = self.vectorizer.get_feature_names_out()
        rows = []
        for i, weights in enumerate(self.svd.components_[:n_components]):
            rows.append({'component': i+1,
                'positive_terms': ', '.join(terms[np.argsort(weights)[-n_terms:][::-1]]),
                'negative_terms': ', '.join(terms[np.argsort(weights)[:n_terms]])})
        return pd.DataFrame(rows)
