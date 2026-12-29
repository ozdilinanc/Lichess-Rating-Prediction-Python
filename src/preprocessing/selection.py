"""Özellik seçimi: korelasyon filtresi, RF önemi, ileri seçim (forward selection)."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import Ridge

from src.preprocessing._base import FrameTransformer


class _Selector(FrameTransformer):
    def _transform(self, X):
        return X[self.out_columns_]


class CorrelationFilter(_Selector):
    """Fazlalık (redundant) özellik atma: |korelasyon| > eşik ise sonraki sütun atılır."""

    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def _fit(self, X, y):
        corr = X.corr().abs()
        keep = []
        for c in X.columns:
            if all(corr.loc[c, k] <= self.threshold for k in keep):
                keep.append(c)
        self.out_columns_ = keep
        self.dropped_ = [c for c in X.columns if c not in keep]


class ImportanceSelector(_Selector):
    """Random Forest özellik önemine göre ilk k özelliği seçer (eğitim verisinde)."""

    def __init__(self, k=10, n_estimators=100, max_rows=50000):
        self.k, self.n_estimators, self.max_rows = k, n_estimators, max_rows

    def _fit(self, X, y):
        idx = np.arange(len(X))
        if len(X) > self.max_rows:
            idx = np.random.default_rng(42).choice(len(X), self.max_rows, replace=False)
        rf = RandomForestRegressor(n_estimators=self.n_estimators, min_samples_leaf=2,
                                   random_state=42, n_jobs=-1)
        rf.fit(X.iloc[idx], np.asarray(y)[idx])
        self.importances_ = dict(zip(X.columns, rf.feature_importances_))
        order = np.argsort(rf.feature_importances_)[::-1][: self.k]
        self.out_columns_ = [X.columns[i] for i in sorted(order)]


class ForwardSelector(_Selector):
    """İleri seçim (Forward Feature Selection): hızlı bir Ridge ile, k özelliğe kadar."""

    def __init__(self, k=10, max_rows=20000):
        self.k, self.max_rows = k, max_rows

    def _fit(self, X, y):
        idx = np.arange(len(X))
        if len(X) > self.max_rows:
            idx = np.random.default_rng(42).choice(len(X), self.max_rows, replace=False)
        sfs = SequentialFeatureSelector(Ridge(), n_features_to_select=self.k, direction="forward", cv=3)
        sfs.fit(X.iloc[idx], np.asarray(y)[idx])
        self.out_columns_ = list(X.columns[sfs.get_support()])
