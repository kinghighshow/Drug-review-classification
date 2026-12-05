"""Plots for the analysis and presentation, exported to figures/."""

from src import config


class ReviewVisualizer:
    """Confusion matrices, explained-variance plots and model comparison charts."""

    def __init__(self, output_dir=config.FIGURES_DIR):
        self.output_dir = output_dir

    def confusion_matrix(self, cm, title):
        """Plot one confusion matrix with counts, labelled True Label / Predicted Label."""
        raise NotImplementedError

    def confusion_matrices_side_by_side(self, cms: dict):
        """Plot all three confusion matrices next to each other."""
        raise NotImplementedError

    def explained_variance(self, svd, pca):
        """Plot cumulative explained variance for PCA and SVD."""
        raise NotImplementedError

    def metrics_comparison(self, summary_df):
        """Grouped bar chart of the metrics for each model."""
        raise NotImplementedError

    def save(self, fig, name):
        """Export a figure as PNG and HTML to figures/."""
        raise NotImplementedError
