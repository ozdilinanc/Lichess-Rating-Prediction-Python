"""Veri temizleme: eksik değer doldurma, aykırı değer işleme, tekrarlanan kayıt."""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

from src.preprocessing._base import FrameTransformer


def make_imputer(kind: str, indicator: bool = False):
    """Eksik değer doldurucu. kind: mean / median / mode / constant / knn.
    Doldurulan değerler yalnızca eğitim verisinden öğrenilir (fit).
    indicator=True: eksikti bilgisini taşıyan 0/1 sütunu eklenir (eksiklik bilgi taşıyorsa korunur)."""
    if kind == "mean":
        imp = SimpleImputer(strategy="mean", add_indicator=indicator)
    elif kind == "median":
        imp = SimpleImputer(strategy="median", add_indicator=indicator)
    elif kind == "mode":
        imp = SimpleImputer(strategy="most_frequent", add_indicator=indicator)
    elif kind == "constant":
        imp = SimpleImputer(strategy="constant", fill_value=0, add_indicator=indicator)
    elif kind == "knn":
        imp = KNNImputer(n_neighbors=5, add_indicator=indicator)
    else:
        raise ValueError(kind)
    return imp.set_output(transform="pandas")


class OutlierHandler(FrameTransformer):
    """Aykırı değerleri eğitim verisinden öğrenilen sınırlara kırpar (winsorizing).

    method="iqr":    [Q1 - factor*IQR, Q3 + factor*IQR]   (factor genelde 1.5)
    method="zscore": [mean - factor*std, mean + factor*std] (factor genelde 3)
    """

    def __init__(self, method="iqr", factor=1.5):
        self.method, self.factor = method, factor

    def _fit(self, X, y):
        if self.method == "iqr":
            q1, q3 = X.quantile(0.25), X.quantile(0.75)
            iqr = q3 - q1
            self.lower_, self.upper_ = q1 - self.factor * iqr, q3 + self.factor * iqr
            # IQR = 0 (ör. %79'u sıfır olan time_pressure_share): kırpma sütunu sabite çevirirdi,
            # bu sütunlar kırpılmaz.
            zero = iqr <= 0
            self.lower_[zero], self.upper_[zero] = -np.inf, np.inf
        elif self.method == "zscore":
            m, s = X.mean(), X.std(ddof=0)
            self.lower_, self.upper_ = m - self.factor * s, m + self.factor * s
        else:
            raise ValueError(self.method)

    def _transform(self, X):
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def count_outliers(self, X):
        """Sütun başına sınır dışı değer sayısı (raporlama için)."""
        X = self._frame(X)
        return ((X < self.lower_) | (X > self.upper_)).sum()


def drop_duplicates_and_bots(df: pd.DataFrame) -> pd.DataFrame:
    """Tekrarlanan (game_id, player) kayıtlarını kaldırır. (Botlar örneklemede zaten elendi.)"""
    keys = [c for c in ("game_id", "player") if c in df.columns]
    return df.drop_duplicates(subset=keys or None).reset_index(drop=True)
