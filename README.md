# Drug Review Sentiment Classification

**PROG8245 Final Project.** Binary sentiment classification of patient drug reviews, comparing a sparse Naive Bayes baseline with two Logistic Regression models that first reduce 5,000 TF-IDF features to 100 components.

**[Open the notebook](drug_review_classification.ipynb)** · **[HTML report](drug_review_classification.html)** · [Figures](figures/) · [Result tables](results/)

## Team

| Member | Role |
|---|---|
| Sultan | Team lead: repo, integration, evaluation, visuals, model comparison, live demo, README |
| John | Data loading, cleaning and EDA; one-review walkthrough |
| Antonio | TF-IDF features, stopword policy, Naive Bayes baseline |
| Eche | TruncatedSVD and PCA with Logistic Regression, explained variance, component sweep |

## Pipelines

| # | Pipeline |
|---|----------|
| 1 | TF-IDF → Multinomial Naive Bayes (baseline) |
| 2 | TF-IDF → TruncatedSVD (100 components) → Logistic Regression |
| 3 | TF-IDF → dense → StandardScaler → PCA (100 components) → Logistic Regression |
| ref | TF-IDF → Logistic Regression (reference only: isolates the effect of the reduction) |

Each model is a scikit-learn `Pipeline` from raw text to prediction, so every step is fit on training data only, including inside cross-validation folds.

```mermaid
flowchart LR
    A[drugLibTrain_raw.tsv<br/>drugLibTest_raw.tsv] --> B[DrugReviewLoader<br/>join fields, clean, label,<br/>dedupe, sample]
    B --> C{Stratified<br/>75/25 split}
    C -->|1,422 train| D[DeterministicTfidf<br/>5,000 uni+bigrams]
    D --> E[Multinomial NB]
    D --> F[TruncatedSVD 100] --> G[Logistic Regression]
    D --> H[Dense + StandardScaler<br/>+ PCA 100] --> I[Logistic Regression]
    C -->|475 test| J[Evaluation: metrics,<br/>confusion matrices, analysis]
    E --> J
    G --> J
    I --> J
```

## Dataset

Kallumadi, S. & Grer, F. (2018). *Drug Reviews (Druglib.com)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55G6J ([dataset page](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com))

> The raw data is not committed because of the dataset licence. See [`data/README.md`](data/README.md).

1. Combine `drugLibTrain_raw.tsv` (3,107 rows) and `drugLibTest_raw.tsv` (1,036 rows): 4,143 reviews. The UCI files are a plain random split; combining them lets us deduplicate across both files and control class balance and stratification.
2. Join `benefitsReview`, `sideEffectsReview` and `commentsReview`; decode HTML entities, strip quotes, normalise whitespace. One empty review is dropped.
3. Label ratings 1–4 as negative (0) and 8–10 as positive (1); drop 5–7.
4. Remove duplicate texts (case-insensitive): 28 rows.
5. Keep all 897 unique negatives and sample 1,000 of 2,305 unique positives: **1,897 reviews** (47% / 53%).
6. Stratified 75/25 split, `random_state=42`: **1,422 train / 475 test**.

**Features.** TF-IDF fit on training text: 5,000 unigrams and bigrams, `min_df=2`, sublinear TF. The stopword list is scikit-learn's English list minus negations (`no`, `not`, `never`, …) and `side`, `very`, `too`, `against` (303 stopwords). Feature selection breaks frequency ties alphabetically, so the vocabulary does not depend on the platform.

## Results

**Test set** (475 reviews; positive class = 1):

| Model | Accuracy | Precision | Recall | F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|
| Naive Bayes | **0.798** | 0.762 | **0.896** | **0.824** | **0.601** | 0.888 |
| SVD + LR | 0.773 | 0.747 | 0.860 | 0.799 | 0.547 | 0.864 |
| PCA + LR | 0.785 | **0.776** | 0.832 | 0.803 | 0.569 | 0.860 |
| *LR, full TF-IDF (reference)* | *0.798* | *0.767* | *0.884* | *0.822* | *0.599* | ***0.890*** |

**5-fold cross-validation on the training set** (mean ± std):

| Model | Accuracy | F1 | MCC | ROC-AUC |
|---|---|---|---|---|
| Naive Bayes | 0.777 ± 0.020 | 0.806 ± 0.017 | 0.559 ± 0.041 | 0.861 ± 0.015 |
| SVD + LR | 0.757 ± 0.031 | 0.786 ± 0.025 | 0.515 ± 0.062 | 0.835 ± 0.022 |
| PCA + LR | 0.736 ± 0.010 | 0.756 ± 0.012 | 0.471 ± 0.020 | 0.823 ± 0.018 |
| *LR, full TF-IDF* | *0.783 ± 0.025* | *0.806 ± 0.023* | *0.566 ± 0.051* | *0.864 ± 0.023* |

- Naive Bayes and Logistic Regression on the full features perform the same; the classifier choice matters little.
- Reducing to 100 components costs 1–3 accuracy points on the test set and 3–5 in cross-validation (compared with LR on the full features).
- SVD and PCA swap order between the test set and cross-validation; the difference between them is within the fold-to-fold spread.
- All models miss more negative reviews than positive ones (more false positives than false negatives).

<p>
<img src="figures/confusion_matrices.png" alt="Confusion matrices" width="100%"/>
</p>
<p>
<img src="figures/model_comparison.png" alt="Model comparison" width="49%"/>
<img src="figures/explained_variance.png" alt="Explained variance" width="49%"/>
</p>

The notebook also covers: named SVD components, Naive Bayes top terms, a component sweep (k = 10–200), a one-review walkthrough, an "Ask the models" demo, the most confident mistakes, an SVD semantic map, accuracy by condition, written answers to the analysis questions, and limitations.

## Project structure

```
├── drug_review_classification.ipynb   # main notebook (run this)
├── drug_review_classification.html    # executed HTML export
├── data/                  # raw TSVs go here (not committed)
├── figures/               # charts as PNG (+ Plotly HTML)
├── results/               # metrics, CV folds, variance, sweep, error analysis (CSV / JSON)
├── src/
│   ├── config.py          # shared settings (seed, TF-IDF and reduction parameters)
│   ├── data_loader.py     # DrugReviewLoader: load, clean, label, dedupe, sample, split
│   ├── features.py        # DeterministicTfidf, stopword policy, component helpers
│   ├── models.py          # pipelines and ModelSuite: fit, evaluate, cross-validate
│   └── visuals.py         # ReviewVisualizer: all charts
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

1. Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com) and put `drugLibTrain_raw.tsv` and `drugLibTest_raw.tsv` in `data/`, or set `DRUGLIB_DATA_DIR` to their folder.
2. Run the notebook top to bottom (about 2 minutes):

   ```bash
   jupyter notebook drug_review_classification.ipynb
   ```

   or headless, regenerating the HTML export:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace drug_review_classification.ipynb
   jupyter nbconvert --to html drug_review_classification.ipynb
   ```

3. To test your own text, edit `my_review` in section 13 and re-run that cell.

Each run rewrites `figures/` and `results/`. With the pinned versions, results are reproducible on the same machine. Across operating systems or CPUs, floating-point differences in the randomized SVD/PCA solvers can still change a few predictions.
