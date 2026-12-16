# Data

The raw data is **not** committed to this repository because of the dataset licence.

1. Download the dataset from the UCI Machine Learning Repository:
   https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com
2. Extract it and put these two files directly in this `data/` folder:

```
data/
├── drugLibTrain_raw.tsv   # 3,107 reviews
└── drugLibTest_raw.tsv    # 1,036 reviews
```

`.gitignore` already ignores them, so they won't be committed by accident.

`DrugReviewLoader` (in `src/data_loader.py`) reads both files and combines them. It then joins `benefitsReview`, `sideEffectsReview` and `commentsReview` into one text field and applies the labelling, deduplication and sampling rules in the main README (final dataset: 897 negative + 1,000 positive = 1,897 reviews).

Citation: Kallumadi, S. & Grer, F. (2018). *Drug Reviews (Druglib.com)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55G6J
