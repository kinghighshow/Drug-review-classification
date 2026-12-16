# Drug Review Sentiment Classification

**PROG8245 Final Project.** This project does binary sentiment classification of patient drug reviews and compares three text classification pipelines, two of which use dimensionality reduction:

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

### Data preparation

1. Combine `drugLibTrain_raw.tsv` (3,107 rows) and `drugLibTest_raw.tsv` (1,036 rows): 4,143 reviews.
2. Build each review's text by joining `benefitsReview`, `sideEffectsReview` and `commentsReview`; decode HTML entities, strip quotes, normalise whitespace. One empty review is dropped.
3. Label by `rating` (1–10):
   - **Negative (0):** rating 1–4.
   - **Positive (1):** rating 8–10.
   - Ratings 5–7 are dropped.
4. Remove duplicate review texts (case-insensitive) so no review can appear in both train and test: 28 removed (5 negative, 23 positive).
5. Keep all **897** unique negatives and sample **1,000** of the 2,305 unique positives (`random_state=42`): **1,897 reviews** (47% / 53%).
6. Stratified 75/25 split with `random_state=42`: **1,422 train / 475 test**.

The original plan said 902 negatives and 1,902 reviews; that was the count before removing the 5 duplicate negative reviews.

Because the classes are slightly unbalanced, F1 and the confusion matrices are reported alongside accuracy.

### Features

TF-IDF fit on the training reviews only: 5,000 features, unigrams and bigrams, `min_df=2`, `sublinear_tf=True`. The stopword list is scikit-learn's English list **minus** negations (`no`, `not`, `never`, `without`, …) and the context words `side`, `very`, `too` and `against`, so phrases like "did not help" and "no side effects" survive (303 stopwords instead of 318).

## Results

Test set, 475 reviews (225 negative, 250 positive). Positive class = 1.

| Model | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | **0.802** | 0.764 | **0.904** | **0.828** | **0.798** |
| TF-IDF → SVD(100) + Logistic Regression | 0.771 | 0.744 | 0.860 | 0.798 | 0.766 |
| TF-IDF → Scaler → PCA(100) + Logistic Regression | 0.773 | **0.767** | 0.816 | 0.791 | 0.771 |

- Naive Bayes on the full TF-IDF is best overall. Reducing 5,000 features to 100 costs about 3 accuracy points.
- PCA + LR has the most balanced errors: it catches the most negative reviews (163 of 225).
- 100 components keep 24.1% of the TF-IDF variance with SVD and 16.0% of the standardised variance with PCA; sentiment lives in a few low-variance directions, so variance is a poor guide to accuracy.

Figures are in [`figures/`](figures/) (PNG, plus interactive Plotly HTML for the comparison, explained variance and semantic map) and tables in [`results/`](results/). The full write-up, including answers to the analysis questions, is in the team notebook ([`notebooks/drug_review_classification.ipynb`](notebooks/drug_review_classification.ipynb), also exported as [HTML](notebooks/drug_review_classification.html)).

Extras in the notebook: one-review walkthrough, "Ask the models" live demo, named SVD components, Naive Bayes top words, hall of shame (most confident mistakes), SVD semantic map, component sweep k = 10…200, accuracy by medical condition.

## Project structure

```
├── data/                  # raw TSVs go here (not committed)
├── figures/               # all charts as PNG (+ Plotly HTML)
├── notebooks/
│   ├── drug_review_classification.ipynb      # main team notebook (run this)
│   ├── drug_review_classification.html       # HTML export of the main notebook
│   ├── john_data_eda.ipynb                   # full data preparation + EDA
│   ├── antonio_naive_bayes_baseline.ipynb    # Model 1 (Naive Bayes) analysis
│   └── Echezona_Oji_PROG8245_Final_Project.ipynb  # SVD/PCA stage notebook (reference)
├── results/               # metrics, variance, sweep, hall of shame (CSV / JSON)
├── src/
│   ├── config.py          # shared constants (random state, TF-IDF + reduction settings)
│   ├── data_loader.py     # DrugReviewLoader: load, clean, label, dedupe, sample, split
│   ├── features.py        # FeatureBuilder: TF-IDF (stopword policy), SVD, PCA
│   ├── models.py          # ModelSuite: train + evaluate the three pipelines
│   └── visuals.py         # ReviewVisualizer: confusion matrices, variance, comparison, extras
└── requirements.txt       # pinned versions
```

## How to run

Requires Python 3.12 or 3.13.

```bash
git clone https://github.com/kinghighshow/Drug-review-classification.git
cd Drug-review-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com) and put `drugLibTrain_raw.tsv` and `drugLibTest_raw.tsv` in `data/` (see [`data/README.md`](data/README.md)). To keep them elsewhere, set `DRUGLIB_DATA_DIR` to that folder.
2. Open and run the main notebook top to bottom (about 1 minute):

   ```bash
   jupyter notebook notebooks/drug_review_classification.ipynb
   ```

   Or run it headless and regenerate the HTML export:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/drug_review_classification.ipynb
   jupyter nbconvert --to html notebooks/drug_review_classification.ipynb
   ```

3. To try your own review, edit `my_review` in section 12 ("Ask the models") and re-run that cell.

Every run rewrites `figures/` and `results/`. With the pinned versions the numbers above reproduce exactly.

## Team

| Member | Role |
|---|---|
| Sultan | Team lead: repo, integration, evaluation, visuals, model comparison, live demo, README |
| John | Data loading, cleaning and EDA; one-review walkthrough |
| Antonio | TF-IDF features, stopword policy, Naive Bayes baseline |
| Eche | TruncatedSVD and PCA with Logistic Regression, explained variance, component sweep |

## Use of AI tools

AI assistance (Claude, by Anthropic) was used for parts of the code integration, charts and written documentation in this repository. All results come from running the code here.
