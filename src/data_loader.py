"""DrugReviewLoader: load, clean, label, deduplicate, sample and split the DrugLib reviews."""
import html
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from src import config

class DrugReviewLoader:
    def __init__(self, train_path=config.TRAIN_FILE, test_path=config.TEST_FILE,
                 random_state=config.RANDOM_STATE):
        self.train_path, self.test_path = train_path, test_path
        self.random_state = random_state
        self.audit = {}

    def load_raw(self):
        frames = []
        for path in (self.train_path, self.test_path):
            df = pd.read_csv(path, sep='\t')
            df = df.rename(columns={df.columns[0]: 'review_id'})
            frames.append(df)
        result = pd.concat(frames, ignore_index=True)
        self.audit['raw_rows'] = len(result)
        return result

    def build_text(self, df):
        df = df.copy()
        def clean(value):
            return re.sub(r'\s+', ' ', html.unescape(str(value))).strip().strip('"\'').strip()
        df['text'] = df[config.TEXT_COLUMNS].fillna('').apply(
            lambda row: ' '.join(clean(v) for v in row), axis=1).map(clean)
        self.audit['empty_text_rows'] = int(df.text.eq('').sum())
        return df.loc[df.text.ne('')].copy()

    def label(self, df):
        ratings = pd.to_numeric(df.rating, errors='raise')
        df = df.loc[ratings.between(1, 4) | ratings.between(8, 10)].copy()
        df['label'] = (pd.to_numeric(df.rating) >= 8).astype(int)
        # Case-insensitive text identity prevents duplicated reviews crossing splits.
        df['_text_key'] = df.text.str.casefold()
        conflicts = df.groupby('_text_key').label.nunique()
        ambiguous = conflicts[conflicts > 1].index
        self.audit['conflicting_text_groups_removed'] = len(ambiguous)
        df = df.loc[~df._text_key.isin(ambiguous)].copy()
        self.audit['duplicate_rows_removed'] = int(df._text_key.duplicated().sum())
        df = df.drop_duplicates('_text_key').drop(columns='_text_key')
        self.audit['eligible_negatives'] = int(df.label.eq(0).sum())
        self.audit['eligible_positives'] = int(df.label.eq(1).sum())
        return df

    def sample(self, df):
        positives = df.loc[df.label.eq(1)]
        if len(positives) < config.N_POSITIVE_SAMPLES:
            raise ValueError('Not enough unique positive reviews for the configured sample.')
        return pd.concat([df.loc[df.label.eq(0)], positives.sample(
            n=config.N_POSITIVE_SAMPLES, random_state=self.random_state)], ignore_index=True)

    def split(self, df):
        return train_test_split(df.text, df.label, test_size=config.TEST_SIZE,
                                stratify=df.label, random_state=self.random_state)

    def load(self):
        self.sampled_ = self.sample(self.label(self.build_text(self.load_raw())))
        split = self.split(self.sampled_)
        self.audit.update(sample_rows=len(self.sampled_), train_rows=len(split[0]), test_rows=len(split[1]))
        return split
