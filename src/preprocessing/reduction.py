"""Veri indirgeme ve boyut indirgeme: PCA ve tabakalı örnekleme."""
import pandas as pd
from sklearn.decomposition import PCA


def make_pca(variance: float = 0.95) -> PCA:
    """Açıklanan varyansın `variance` oranına ulaştığı kadar bileşen tutan PCA."""
    return PCA(n_components=variance, svd_solver="full", random_state=42).set_output(transform="pandas")


def stratified_sample(df: pd.DataFrame, by: str, frac: float, seed: int = 42):
    """Tabakalı örnekleme (Stratified Sampling). (örnek, {n_before, n_after, reduction_ratio})."""
    s = df.groupby(by, group_keys=False).sample(frac=frac, random_state=seed)
    info = {"n_before": len(df), "n_after": len(s), "reduction_ratio": 1 - len(s) / len(df)}
    return s, info
