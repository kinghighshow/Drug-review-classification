# Drug Review Sentiment Classification

**CSCN8245 Final Project.** This project does binary sentiment classification of patient drug reviews and compares three text classification pipelines, two of which use dimensionality reduction:

| # | Pipeline |
|---|----------|
| 1 | TF-IDF → Multinomial Naive Bayes (baseline) |
| 2 | TF-IDF → TruncatedSVD (100 components) → Logistic Regression |
| 3 | TF-IDF → dense → StandardScaler → PCA (100 components) → Logistic Regression |

All transformers are fit on the training split only.

## Dataset

Kallumadi, S. & Grer, F. (2018). *Drug Reviews (Druglib.com)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55G6J

Dataset page: https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com

> **The raw data is not committed to this repository** because of the dataset licence. Download it yourself and follow [`data/README.md`](data/README.md).

### Data plan

1. Combine `drugLibTrain_raw.tsv` and `drugLibTest_raw.tsv`.
2. Build each review's text by joining `benefitsReview`, `sideEffectsReview` and `commentsReview`.
3. Label by `rating` (1–10):
   - **Negative (0):** rating 1–4. All 902 of these reviews are kept.
   - **Positive (1):** rating 8–10. 1,000 of these are sampled.
   - Ratings 5–7 are dropped.
4. That gives 1,902 reviews (about 53/47). They are split 75/25 into train and test, stratified on the label, with `random_state=42`.

Because the classes are slightly imbalanced, F1 is reported alongside accuracy.

## Project structure

```
├── data/              # raw TSVs go here (not committed)
├── figures/           # exported plots (PNG / HTML)
├── notebooks/         # main analysis notebook
├── src/
│   ├── config.py      # shared constants (random state, TF-IDF + reduction settings)
│   ├── data_loader.py # DrugReviewLoader: load, clean, label, sample, split
│   ├── features.py    # FeatureBuilder: TF-IDF, SVD, PCA
│   ├── models.py      # ModelSuite: train + evaluate the three pipelines
│   └── visuals.py     # ReviewVisualizer: confusion matrices, variance plots, comparisons
└── requirements.txt
```

## How to run

> _Placeholder. These steps will be finalised once the notebook is complete._

```bash
git clone https://github.com/kinghighshow/Drug-review-classification.git
cd Drug-review-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the two TSV files in data/ (see data/README.md)
jupyter notebook notebooks/
```

## Team

- Sultan
- Eche
- John
- Antonio
