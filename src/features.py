"""Text features: deterministic TF-IDF, the stopword policy and helpers for the reduction steps."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from src import config

# Negation words are kept as features. scikit-learn's English stopword list removes
# them, which would turn "did not help" into "did help".
NEGATION_WORDS = frozenset({
    "no", "not", "nor", "never", "none", "nothing",
    "nobody", "neither", "nowhere", "cannot", "without",
})

# Context words the default list also removes but that carry meaning in drug reviews:
# "side" (side effects), "very" and "too" (intensity) and "against".
CONTEXT_WORDS = frozenset({"side", "very", "too", "against"})

# 318 - 11 - 4 = 303 stopwords.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATION_WORDS - CONTEXT_WORDS)


class DeterministicTfidf(BaseEstimator, TransformerMixin):
    """TF-IDF whose max_features selection does not depend on the platform.

    scikit-learn ranks terms by corpus frequency with an unstable sort, so terms tied
    at the cut-off (about 1,900 terms here compete for the last ~480 places) can be
    chosen differently on different machines. This transformer ranks by frequency and
    breaks ties alphabetically, then fits a TfidfVectorizer on that fixed vocabulary.
    It is fit on training text only, so it can sit at the start of a Pipeline.
    """

    def __init__(self, max_features=config.MAX_FEATURES, ngram_range=config.NGRAM_RANGE,
                 min_df=config.MIN_DF, sublinear_tf=config.SUBLINEAR_TF, stop_words=STOP_WORDS):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words

    def fit(self, X, y=None):
        counter = CountVectorizer(ngram_range=self.ngram_range, min_df=self.min_df,
                                  stop_words=self.stop_words)
        counts = counter.fit_transform(X)
        terms = counter.get_feature_names_out()
        frequency = np.asarray(counts.sum(axis=0)).ravel()
        order = np.lexsort((terms, -frequency))          # frequency desc, then term asc
        vocabulary = sorted(terms[order[:self.max_features]])
        self.vectorizer_ = TfidfVectorizer(vocabulary=vocabulary, ngram_range=self.ngram_range,
                                           sublinear_tf=self.sublinear_tf, stop_words=self.stop_words)
        self.vectorizer_.fit(X)
        return self

    def transform(self, X):
        return self.vectorizer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()

    def build_analyzer(self):
        return self.vectorizer_.build_analyzer()


def to_dense(X):
    """Sparse -> dense array, needed before StandardScaler and PCA."""
    if sparse.issparse(X):
        if X.shape[0] * X.shape[1] * 8 > 1_000_000_000:
            raise MemoryError("Dense matrix exceeds 1 GB; use TruncatedSVD instead.")
        return X.toarray()
    return np.asarray(X)


def component_terms(components, feature_names, n_components=10, n_terms=8):
    """Highest and lowest weighted terms for each SVD/PCA component."""
    feature_names = np.asarray(feature_names)
    rows = []
    for i, weights in enumerate(components[:n_components]):
        rows.append({"component": i + 1,
                     "positive_terms": ", ".join(feature_names[np.argsort(weights)[-n_terms:][::-1]]),
                     "negative_terms": ", ".join(feature_names[np.argsort(weights)[:n_terms]])})
    return pd.DataFrame(rows)
