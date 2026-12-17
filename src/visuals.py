"""ReviewVisualizer: the project's matplotlib charts, exported as PNG to figures/."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from src import config

NEG_COLOR, POS_COLOR = '#C44E52', '#55A868'
METHOD_COLORS = {'SVD': '#4776A8', 'PCA': '#DD8452'}

class ReviewVisualizer:
    def __init__(self, output_dir=config.FIGURES_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _draw_cm(ax, cm, title):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', vmin=0, cbar=False, square=True,
                    annot_kws={'fontsize': 14}, linewidths=1, linecolor='white', ax=ax,
                    xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
        ax.set(xlabel='Predicted Label', ylabel='True Label', title=title)
        ax.tick_params(axis='y', rotation=0)

    def confusion_matrix(self, cm, title):
        fig, ax = plt.subplots(figsize=(5,4), layout='constrained')
        self._draw_cm(ax, cm, title)
        return fig

    def confusion_matrices_side_by_side(self, cms):
        fig, axes = plt.subplots(1, len(cms), figsize=(5*len(cms),4), layout='constrained', squeeze=False)
        for ax, (name, cm) in zip(axes[0], cms.items()): self._draw_cm(ax, cm, name)
        return fig

    def explained_variance(self, svd, pca):
        fig, axes = plt.subplots(1,2,figsize=(12,4), layout='constrained')
        for model, name in [(svd,'SVD: original TF-IDF'), (pca,'PCA: standardized TF-IDF')]:
            v=model.explained_variance_ratio_
            axes[0].plot(np.arange(1,len(v)+1), v, label=name)
            axes[1].plot(np.arange(1,len(v)+1), np.cumsum(v), label=name)
        for ax in axes:
            ax.set_xlabel('Components'); ax.legend(fontsize=8); ax.grid(alpha=.2)
        axes[0].set(title='Explained variance per component', ylabel='Variance ratio')
        axes[1].set(title='Cumulative variance (different input scales)', ylabel='Cumulative variance ratio')
        return fig

    def metrics_comparison(self, summary_df):
        fig, ax = plt.subplots(figsize=(10,4), layout='constrained')
        summary_df[['accuracy','precision','recall','f1']].plot.bar(ax=ax, rot=0)
        ax.set(ylim=(0,1), ylabel='Score', title='Test performance | positive class = 1')
        ax.legend(loc='lower right'); ax.grid(axis='y',alpha=.2)
        return fig

    def top_words(self, top_words_df, n=15):
        """Bar chart of the Naive Bayes terms that most favour each class."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
        for ax, col, color, title in [(axes[0], 'top_negative', NEG_COLOR, 'Most negative terms'),
                                      (axes[1], 'top_positive', POS_COLOR, 'Most positive terms')]:
            rows = top_words_df.head(n)
            score = rows[col + '_log_ratio'].abs()
            ax.barh(rows[col][::-1], score[::-1], color=color)
            ax.set(title=title, xlabel='|log P(term | positive) - log P(term | negative)|')
            ax.grid(axis='x', alpha=.2)
        fig.suptitle('Naive Bayes: terms that push a review to each class', fontweight='bold')
        return fig

    def component_sweep(self, sweep_df):
        """Validation F1 and fit time for SVD and PCA across k components."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
        for method, rows in sweep_df.groupby('method'):
            color = METHOD_COLORS.get(method)
            axes[0].plot(rows.k, rows.validation_f1, marker='o', ms=4, label=method, color=color)
            axes[1].plot(rows.k, rows.cumulative_variance, marker='o', ms=4, label=method, color=color)
        axes[0].axvline(config.N_COMPONENTS, ls='--', color='grey', lw=1)
        axes[1].axvline(config.N_COMPONENTS, ls='--', color='grey', lw=1)
        axes[0].set(title='Validation F1 by number of components', xlabel='Components (k)', ylabel='Validation F1')
        axes[1].set(title='Cumulative explained variance', xlabel='Components (k)', ylabel='Variance ratio')
        for ax in axes:
            ax.legend(); ax.grid(alpha=.2)
        return fig

    def semantic_map(self, coords, labels, x_terms, y_terms, x_name, y_name):
        """Scatter of reviews on two SVD components, coloured by true sentiment."""
        fig, ax = plt.subplots(figsize=(9, 7), layout='constrained')
        labels = np.asarray(labels)
        for value, name, color in [(0, 'Negative', NEG_COLOR), (1, 'Positive', POS_COLOR)]:
            mask = labels == value
            ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=.55, color=color, label=name)
        ax.axhline(0, color='grey', lw=.6); ax.axvline(0, color='grey', lw=.6)
        box = dict(boxstyle='round', fc='white', ec='lightgrey', alpha=.9)
        ax.text(.99, .02, '→ ' + x_terms, transform=ax.transAxes, ha='right', fontsize=9, bbox=box)
        ax.text(.01, .98, '↑ ' + y_terms, transform=ax.transAxes, va='top', fontsize=9, bbox=box)
        ax.set(xlabel=x_name, ylabel=y_name, title='SVD semantic map of the test reviews')
        ax.legend(title='True sentiment', loc='lower left')
        return fig

    def cv_summary(self, cv_df, metrics=('accuracy', 'f1', 'roc_auc', 'mcc')):
        """Mean ± standard deviation across cross-validation folds for each model."""
        models = list(dict.fromkeys(cv_df.model))
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4), layout='constrained', sharey=False)
        for ax, metric in zip(axes, metrics):
            stats = cv_df.groupby('model')[metric].agg(['mean', 'std']).reindex(models)
            ax.errorbar(stats['mean'], np.arange(len(models)), xerr=stats['std'], fmt='o', capsize=4, color='#4776A8')
            for _, row in cv_df.iterrows():
                ax.scatter(row[metric], models.index(row.model) + 0.18, s=8, color='grey', alpha=.6)
            ax.set_yticks(np.arange(len(models)), models if ax is axes[0] else [''] * len(models))
            ax.invert_yaxis(); ax.grid(axis='x', alpha=.3); ax.set_title(metric.replace('_', ' ').upper() if metric in ('mcc', 'roc_auc') else metric.capitalize())
        fig.suptitle('5-fold cross-validation on the training set (mean ± std; grey dots = folds)', fontweight='bold')
        return fig

    def save(self, fig, name):
        path=self.output_dir / f'{name}.png'
        fig.savefig(path, dpi=160, bbox_inches='tight')
        return path
