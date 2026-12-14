"""ModelSuite: trains and evaluates the three classification pipelines."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src import config

class ModelSuite:
    def __init__(self, random_state=config.RANDOM_STATE):
        self.random_state = random_state
        self.models, self.results, self.fit_seconds = {}, {}, {}

    def _fit(self, name, model, X, y):
        start = perf_counter()
        self.models[name] = model.fit(X, y)
        self.fit_seconds[name] = perf_counter() - start
        return self.models[name]

    def train_naive_bayes(self, X_train, y_train):
        return self._fit('Naive Bayes', MultinomialNB(), X_train, y_train)

    def train_svd_logreg(self, X_train, y_train):
        return self._fit('SVD + LR', LogisticRegression(max_iter=3000,
            random_state=self.random_state), X_train, y_train)

    def train_pca_logreg(self, X_train, y_train):
        return self._fit('PCA + LR', LogisticRegression(max_iter=3000,
            random_state=self.random_state), X_train, y_train)

    def evaluate(self, name, X_test, y_test):
        name = 'Naive Bayes' if name == 'naive_bayes' else name
        start = perf_counter()
        pred = self.models[name].predict(X_test)
        self.results[name] = dict(accuracy=accuracy_score(y_test, pred),
            precision=precision_score(y_test, pred, zero_division=0),
            recall=recall_score(y_test, pred, zero_division=0),
            f1=f1_score(y_test, pred, zero_division=0),
            macro_f1=f1_score(y_test, pred, average='macro', zero_division=0),
            fit_seconds=self.fit_seconds[name], predict_seconds=perf_counter()-start,
            confusion_matrix=confusion_matrix(y_test, pred, labels=[0,1]), predictions=pred)
        return self.results[name]

    def summary(self):
        return pd.DataFrame({name: {k:v for k,v in result.items()
            if np.isscalar(v)} for name, result in self.results.items()}).T.rename_axis('model')

    def top_words_naive_bayes(self, feature_names, n=20):
        """Return the n terms that most favour each class in the Naive Bayes model.

        Each term is ranked by log P(term | positive) - log P(term | negative):
        large positive values point to positive reviews, large negative values to
        negative reviews.
        """
        model = self.models["Naive Bayes"]
        log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        order = np.argsort(log_ratio)
        feature_names = np.asarray(feature_names)
        return pd.DataFrame({
            "top_negative": feature_names[order[:n]],
            "top_negative_log_ratio": log_ratio[order[:n]],
            "top_positive": feature_names[order[::-1][:n]],
            "top_positive_log_ratio": log_ratio[order[::-1][:n]],
        })

    def confident_mistakes(self, name, X_test, texts, y_test, n=3):
        """Return the n test reviews this model got wrong with the most confidence.

        Confidence is the probability the model gave to its (wrong) predicted class.
        """
        model = self.models[name]
        proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
        pred = (proba >= 0.5).astype(int)
        frame = pd.DataFrame({"text": np.asarray(texts), "true_label": np.asarray(y_test),
                              "predicted_label": pred, "p_positive": proba},
                             index=getattr(texts, "index", None))
        wrong = frame.loc[frame.true_label.ne(frame.predicted_label)].copy()
        wrong["confidence"] = np.where(wrong.predicted_label.eq(1), wrong.p_positive, 1 - wrong.p_positive)
        return wrong.sort_values("confidence", ascending=False).head(n)
