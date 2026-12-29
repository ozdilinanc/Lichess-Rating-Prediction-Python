"""Ortak taban: DataFrame girdisini özellik adlarıyla korur, DataFrame döndürür."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FrameTransformer(BaseEstimator, TransformerMixin):
    """Alt sınıflar `_fit(X: DataFrame, y)` ve `_transform(X: DataFrame) -> DataFrame` yazar."""

    def _frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        cols = getattr(self, "columns_", None)
        return pd.DataFrame(np.asarray(X), columns=cols)

    def fit(self, X, y=None):
        X = self._frame(X)
        self.columns_ = list(X.columns)
        self._fit(X, y)
        return self

    def transform(self, X):
        return self._transform(self._frame(X))

    def get_feature_names_out(self, input_features=None):
        return np.array(getattr(self, "out_columns_", self.columns_))
