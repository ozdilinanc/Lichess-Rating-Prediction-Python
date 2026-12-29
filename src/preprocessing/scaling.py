"""Normalizasyon: Min-Max, Z-Score, Decimal Scaling, ortalama mutlak sapma (MAD) standardizasyonu."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.preprocessing._base import FrameTransformer


class DecimalScaler(FrameTransformer):
    """Ondalık ölçekleme: x / 10^j, j en küçük tamsayı öyle ki eğitimde max|x| / 10^j < 1."""

    def _fit(self, X, y):
        mx = X.abs().max().replace(0, 1)
        self.j_ = np.floor(np.log10(mx)).astype(int) + 1

    def _transform(self, X):
        return X / (10.0 ** self.j_)


class MADScaler(FrameTransformer):
    """(x - ortalama) / ortalama mutlak sapma; ikisi de eğitim verisinden."""

    def _fit(self, X, y):
        self.mean_ = X.mean()
        self.mad_ = (X - self.mean_).abs().mean().replace(0, 1)

    def _transform(self, X):
        return (X - self.mean_) / self.mad_


def make_scaler(kind: str):
    """kind: minmax / zscore / decimal / mad."""
    if kind == "minmax":
        return MinMaxScaler().set_output(transform="pandas")
    if kind == "zscore":
        return StandardScaler().set_output(transform="pandas")
    if kind == "decimal":
        return DecimalScaler()
    if kind == "mad":
        return MADScaler()
    raise ValueError(kind)
