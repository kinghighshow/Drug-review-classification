"""Training and evaluating the three classification pipelines."""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB

from src import config


class ModelSuite:
    """Holds the NB baseline and the SVD and PCA logistic regression models, plus their metrics."""

    def __init__(self, random_state=config.RANDOM_STATE):
        self.random_state = random_state
        self.models = {}
        self.results = {}

    def train_naive_bayes(self, X_train, y_train):
        """Model 1: Multinomial Naive Bayes on TF-IDF features."""
        model = MultinomialNB()  # works directly on the sparse TF-IDF matrix
        model.fit(X_train, y_train)
        self.models["naive_bayes"] = model
        return model

    def top_words_naive_bayes(self, feature_names, n=20):
        """Return the n terms that most favour each class in the Naive Bayes model.

        Each term is ranked by log P(term | positive) - log P(term | negative):
        large positive values point to positive reviews, large negative values to
        negative reviews.
        """
        model = self.models["naive_bayes"]
        log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        order = np.argsort(log_ratio)
        feature_names = np.asarray(feature_names)
        return pd.DataFrame({
            "top_negative": feature_names[order[:n]],
            "top_positive": feature_names[order[::-1][:n]],
        })

    def train_svd_logreg(self, X_train, y_train):
        """Model 2: Logistic Regression on SVD features."""
        raise NotImplementedError

    def train_pca_logreg(self, X_train, y_train):
        """Model 3: Logistic Regression on PCA features."""
        raise NotImplementedError

    def evaluate(self, name, X_test, y_test):
        """Store accuracy, precision, recall, F1 and the confusion matrix for one model."""
        raise NotImplementedError

    def summary(self):
        """Return a DataFrame comparing the metrics of all trained models."""
        raise NotImplementedError
