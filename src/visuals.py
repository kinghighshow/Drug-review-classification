"""Matplotlib integration support; all required static plots export as PNG."""
import matplotlib.pyplot as plt
import numpy as np
from src import config

class ReviewVisualizer:
    def __init__(self, output_dir=config.FIGURES_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _draw_cm(ax, cm, title):
        ax.imshow(cm, cmap='Blues', vmin=0)
        for (i,j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha='center', va='center',
                    color='white' if value > cm.max()/2 else 'black', fontsize=13)
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=['Negative','Positive'],
            yticklabels=['Negative','Positive'], xlabel='Predicted Label', ylabel='True Label', title=title)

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

    def save(self, fig, name):
        path=self.output_dir / f'{name}.png'
        fig.savefig(path, dpi=160, bbox_inches='tight')
        return path
