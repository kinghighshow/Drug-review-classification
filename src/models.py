"""Training and evaluating the three classification pipelines."""

from src import config


class ModelSuite:
    """Holds the NB baseline and the SVD and PCA logistic regression models, plus their metrics."""

    def __init__(self, random_state=config.RANDOM_STATE):
        self.random_state = random_state
        self.models = {}
        self.results = {}

    def train_naive_bayes(self, X_train, y_train):
        """Model 1: Multinomial Naive Bayes on TF-IDF features."""
        raise NotImplementedError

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
