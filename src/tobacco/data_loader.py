import hashlib
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class EpisodeInput:
    sample_id: str
    raw: np.ndarray
    reference: np.ndarray
    actual_measurements: dict


class HistoricalData:
    def __init__(self, root, checkpoint):
        self.path = root / 'data/v1_selected.csv'
        self.df = pd.read_csv(self.path, encoding='utf-8')
        if list(self.df.columns) != checkpoint['all_columns']:
            raise ValueError('CSV/checkpoint column mismatch')
        if self.df.shape != (134, 81) or not np.isfinite(self.df.to_numpy(float)).all():
            raise ValueError('Unexpected real data shape or nonfinite values')
        _, test = train_test_split(np.arange(len(self.df)), test_size=.2, random_state=42)
        excluded = self.df.iloc[test].drop_duplicates()
        train = self.df.merge(excluded, how='left', indicator=True)
        train = train[train['_merge'] == 'left_only'].drop(columns='_merge').reset_index(drop=True)
        scaler = StandardScaler().fit(train.to_numpy())
        np.testing.assert_allclose(scaler.mean_, checkpoint['scaler_mean'], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(scaler.scale_, checkpoint['scaler_scale'], rtol=1e-10, atol=1e-10)
        self.graph_training = train
        self.graph_scaled = (train.to_numpy() - checkpoint['scaler_mean']) / checkpoint['scaler_scale']
        sub, val = train_test_split(np.arange(len(train)), test_size=.1, random_state=42)
        self.episodes = train.iloc[sub].copy()
        # Establish identity once; reset never consults outcome labels.
        self.original_indices = [int(np.flatnonzero((self.df.to_numpy() == row).all(axis=1))[0])
                                 for row in self.episodes.to_numpy()]
        self.test_indices = test.tolist()
        self.validation_count = len(val)
        self.sha256 = fingerprint(self.path)

    def episode(self, position, schema):
        row = self.episodes.iloc[position]
        original = self.original_indices[position]
        return EpisodeInput(f'row_{original}:{self.sha256[:12]}',
                            row[schema.raw_cols].to_numpy(dtype=np.float64),
                            row[schema.process_cols].to_numpy(dtype=np.float64),
                            {c: float(row[c]) for c in schema.fixed_cols})
