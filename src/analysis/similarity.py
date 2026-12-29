"""Benzerlik ve uzaklık ölçümleri (ödev 5.3)."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

_METRIC = {"euclidean": "euclidean", "manhattan": "cityblock", "supremum": "chebyshev",
           "cosine": "cosine", "minkowski": "minkowski"}


def distance_matrix(X: np.ndarray, metric: str, p: float | None = None) -> np.ndarray:
    """Uzaklık matrisi. metric: euclidean / manhattan / minkowski (p) / supremum / cosine."""
    kw = {"p": p} if metric == "minkowski" else {}
    return squareform(pdist(np.asarray(X, dtype=float), metric=_METRIC[metric], **kw))


def gower_matrix(df: pd.DataFrame) -> np.ndarray:
    """Karma türlü veri için Gower uzaklığı: sayısal sütun |fark|/aralık, kategorik 0/1; ortalaması."""
    n, parts = len(df), []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool:
            x = df[c].to_numpy(dtype=float)
            rng = np.nanmax(x) - np.nanmin(x)
            parts.append(np.abs(x[:, None] - x[None, :]) / (rng if rng > 0 else 1.0))
        else:
            x = df[c].astype(str).to_numpy()
            parts.append((x[:, None] != x[None, :]).astype(float))
    return np.mean(parts, axis=0) if parts else np.zeros((n, n))


def hamming_jaccard_binary(df_bin: pd.DataFrame):
    """İkili veri: (Hamming uzaklık matrisi, Jaccard benzerlik matrisi)."""
    B = df_bin.to_numpy(dtype=bool)
    H = squareform(pdist(B, "hamming"))
    J = 1 - squareform(pdist(B, "jaccard"))
    return H, J


def knn_outlier_scores(D: np.ndarray, k: int = 5) -> np.ndarray:
    """k en yakın komşuya ortalama uzaklık (büyük = aykırı olma ihtimali yüksek)."""
    S = np.sort(D, axis=1)[:, 1:k + 1]   # 0. sütun kendine olan uzaklık
    return S.mean(axis=1)
