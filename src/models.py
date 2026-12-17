"""ModelSuite: builds, trains and evaluates the classification pipelines.

Every model is a scikit-learn Pipeline that starts from raw review text, so the
TF-IDF vocabulary, scaler and SVD/PCA components are always fit on the training
data of the current fit only (including inside cross-validation folds).
"""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.features import DeterministicTfidf, to_dense

REQUIRED_MODELS = ["Naive Bayes", "SVD + LR", "PCA + LR"]
REFERENCE_MODEL = "LR (full TF-IDF)"

CV_SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
              "roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy",
              "mcc": "matthews_corrcoef"}


def build_pipelines(n_components=config.N_COMPONENTS, random_state=config.RANDOM_STATE):
    """The three required pipelines plus Logistic Regression on the full TF-IDF matrix."""
    def logreg():
        return LogisticRegression(max_iter=3000, random_state=random_state)
    return {
        "Naive Bayes": Pipeline([("tfidf", DeterministicTfidf()), ("clf", MultinomialNB())]),
        "SVD + LR": Pipeline([("tfidf", DeterministicTfidf()),
                              ("svd", TruncatedSVD(n_components=n_components, n_iter=7,
                                                   random_state=random_state)),
                              ("clf", logreg())]),
        "PCA + LR": Pipeline([("tfidf", DeterministicTfidf()),
                              ("dense", FunctionTransformer(to_dense, accept_sparse=True)),
                              ("scale", StandardScaler()),
                              ("pca", PCA(n_components=n_components, svd_solver="randomized",
                                          iterated_power=7, random_state=random_state)),
                              ("clf", logreg())]),
        REFERENCE_MODEL: Pipeline([("tfidf", DeterministicTfidf()), ("clf", logreg())]),
    }


def positive_proba(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def score(y_true, y_pred, p_pos):
    """Overall metrics (positive class = 1) and per-class precision, recall and F1."""
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], average=None,
                                                       zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, p_pos),
        "per_class": pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": support},
                                  index=["Negative", "Positive"]),
    }


class ModelSuite:
    def __init__(self, n_components=config.N_COMPONENTS, random_state=config.RANDOM_STATE):
        self.random_state = random_state
        self.pipelines = build_pipelines(n_components, random_state)
        self.models, self.results, self.fit_seconds = {}, {}, {}

    def fit(self, name, X_train, y_train):
        start = perf_counter()
        self.models[name] = self.pipelines[name].fit(X_train, y_train)
        self.fit_seconds[name] = perf_counter() - start
        return self.models[name]

    def fit_all(self, X_train, y_train, names=None):
        for name in names or self.pipelines:
            self.fit(name, X_train, y_train)
        return self

    def evaluate(self, name, X_test, y_test):
        model = self.models[name]
        start = perf_counter()
        pred = model.predict(X_test)
        p_pos = positive_proba(model, X_test)
        result = score(y_test, pred, p_pos)
        result.update(fit_seconds=self.fit_seconds[name], predict_seconds=perf_counter() - start,
                      confusion_matrix=confusion_matrix(y_test, pred, labels=[0, 1]),
                      predictions=pred, p_positive=p_pos)
        self.results[name] = result
        return result

    def summary(self, names=None):
        names = names or list(self.results)
        return pd.DataFrame({n: {k: v for k, v in self.results[n].items() if np.isscalar(v)}
                             for n in names}).T.rename_axis("model")

    def per_class(self, names=None):
        names = names or list(self.results)
        return pd.concat({n: self.results[n]["per_class"] for n in names}, names=["model", "class"])

    def cross_validate(self, X, y, names=None, folds=5):
        """Stratified k-fold CV of fresh, unfitted pipelines; returns per-fold scores."""
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state)
        frames = []
        for name in names or self.pipelines:
            fresh = build_pipelines(random_state=self.random_state)[name]
            scores = cross_validate(fresh, X, y, cv=cv, scoring=CV_SCORING)
            frame = pd.DataFrame({m: scores[f"test_{m}"] for m in CV_SCORING})
            frame.insert(0, "fold", np.arange(1, folds + 1))
            frame.insert(0, "model", name)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def top_words_naive_bayes(self, n=20):
        """Terms ranked by log P(term | positive) - log P(term | negative)."""
        model = self.models["Naive Bayes"]
        names = np.asarray(model.named_steps["tfidf"].get_feature_names_out())
        nb = model.named_steps["clf"]
        log_ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
        order = np.argsort(log_ratio, kind="stable")
        return pd.DataFrame({
            "top_negative": names[order[:n]], "top_negative_log_ratio": log_ratio[order[:n]],
            "top_positive": names[order[::-1][:n]], "top_positive_log_ratio": log_ratio[order[::-1][:n]],
        })

    def confident_mistakes(self, name, texts, y_test, n=3):
        """The n test reviews this model got wrong with the highest confidence."""
        result = self.results[name]
        frame = pd.DataFrame({"text": np.asarray(texts), "true_label": np.asarray(y_test),
                              "predicted_label": result["predictions"], "p_positive": result["p_positive"]},
                             index=getattr(texts, "index", None))
        wrong = frame.loc[frame.true_label.ne(frame.predicted_label)].copy()
        wrong["confidence"] = np.where(wrong.predicted_label.eq(1), wrong.p_positive, 1 - wrong.p_positive)
        return wrong.sort_values("confidence", ascending=False).head(n)
