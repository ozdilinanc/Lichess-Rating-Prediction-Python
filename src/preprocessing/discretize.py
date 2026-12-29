"""Ayrıklaştırma: eşit genişlik / eşit frekans kutulama ve kutu düzleştirme."""
import numpy as np

from src.preprocessing._base import FrameTransformer


class Binner(FrameTransformer):
    """Sürekli değerleri kutulara ayırır (sınırlar eğitim verisinden).

    kind:   "width" (eşit genişlik) veya "frequency" (eşit frekans)
    smooth: None -> kutu numarası; "mean"/"median" -> kutunun eğitim ortalaması/medyanı;
            "boundary" -> en yakın kutu sınırı (Smoothing by Bin Boundaries)
    """

    def __init__(self, kind="frequency", n_bins=5, smooth=None):
        self.kind, self.n_bins, self.smooth = kind, n_bins, smooth

    def _fit(self, X, y):
        self.edges_, self.rep_ = {}, {}
        for c in X.columns:
            x = X[c].dropna().to_numpy()
            if self.kind == "width":
                e = np.linspace(x.min(), x.max(), self.n_bins + 1)
            else:
                e = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)))
            self.edges_[c] = e
            idx = self._index(x, e)
            nb = len(e) - 1
            agg = np.mean if self.smooth == "mean" else np.median
            self.rep_[c] = [agg(x[idx == b]) if (idx == b).any() else (e[b] + e[b + 1]) / 2 for b in range(nb)]

    @staticmethod
    def _index(x, e):
        return np.clip(np.digitize(x, e[1:-1], right=False), 0, len(e) - 2)

    def _transform(self, X):
        out = X.copy()
        for c in X.columns:
            e = self.edges_[c]
            x = X[c].to_numpy(dtype=float)
            idx = self._index(np.nan_to_num(x), e)
            if self.smooth in ("mean", "median"):
                val = np.asarray(self.rep_[c])[idx]
            elif self.smooth == "boundary":
                lo, hi = e[idx], e[idx + 1]
                val = np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
            else:
                val = idx.astype(float)
            out[c] = np.where(np.isnan(x), np.nan, val)
        return out
