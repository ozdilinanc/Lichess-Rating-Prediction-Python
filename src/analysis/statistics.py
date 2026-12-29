"""İstatistiksel analiz: ödev 5.1 (verinin tanınması) fonksiyonları."""
import numpy as np
import pandas as pd
from scipy import stats


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Sayısal sütunlar için ortalama, kırpılmış ortalama, medyan, mod, varyans, std,
    ortalama mutlak sapma, çeyrekler, IQR, beş sayı özeti ve çarpıklık."""
    out = {}
    for c in df.select_dtypes("number").columns:
        x = df[c].dropna().astype(float)
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        out[c] = {
            "count": len(x), "mean": x.mean(), "trimmed_mean_10": stats.trim_mean(x, 0.1),
            "median": x.median(), "mode": x.mode().iloc[0] if len(x) else np.nan,
            "variance": x.var(), "std": x.std(),
            "mean_abs_dev": (x - x.mean()).abs().mean(),
            "min": x.min(), "q1": q1, "q3": q3, "max": x.max(), "iqr": q3 - q1,
            "skew": stats.skew(x),
        }
    return pd.DataFrame(out).T


def weighted_mean(df: pd.DataFrame, col: str, weight: str) -> float:
    """Ağırlıklı ortalama."""
    return float(np.average(df[col], weights=df[weight]))


def correlation_tables(df: pd.DataFrame):
    """(korelasyon matrisi, kovaryans matrisi) — sayısal sütunlar."""
    num = df.select_dtypes("number")
    return num.corr(), num.cov()


def chi_square_cramers_v(df: pd.DataFrame, a: str, b: str) -> dict:
    """İki kategorik değişken için Ki-kare testi ve Cramér's V (düzeltmesiz)."""
    table = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    n = table.values.sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if min(table.shape) > 1 else 0.0
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "cramers_v": v}


def attribute_types(df: pd.DataFrame) -> pd.DataFrame:
    """Veri türü: binary / numeric / nominal (sıralı veri yoksa ayrıca belirtilir)."""
    rows = {}
    for c in df.columns:
        s = df[c]
        if s.dtype == bool or set(s.dropna().unique()) <= {0, 1, True, False}:
            t = "binary"
        elif pd.api.types.is_numeric_dtype(s):
            t = "numeric"
        else:
            t = "nominal"
        rows[c] = {"dtype": str(s.dtype), "type": t, "n_unique": s.nunique()}
    return pd.DataFrame(rows).T


def data_audit(df: pd.DataFrame) -> dict:
    """Veri denetimi: eksik, tekrarlanan kayıt, IQR ve Z-Score aykırı değer sayıları."""
    cols = {}
    for c in df.columns:
        row = {"missing": int(df[c].isna().sum()), "outliers_iqr": 0, "outliers_z3": 0}
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool:
            x = df[c].dropna().astype(float)
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            i = q3 - q1
            row["outliers_iqr"] = int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum())
            sd = x.std()
            row["outliers_z3"] = int((((x - x.mean()) / sd).abs() > 3).sum()) if sd > 0 else 0
        cols[c] = row
    return {"rows": len(df), "duplicate_rows": int(df.duplicated(keep=False).sum()),
            "columns": pd.DataFrame(cols).T}


def iqr_outliers_train_bounds(df: pd.DataFrame, train_mask, factor: float = 1.5) -> pd.Series:
    """Sütun başına IQR aykırı sayısı; sınırlar YALNIZCA eğitim satırlarından hesaplanır.

    İşlenmiş veride (eğitim sınırlarıyla kırpılmış) tüm verinin çeyrekleriyle yeniden saymak
    yanıltıcıdır: sınırlar biraz farklı çıkar ve tam sınıra kırpılmış değerler tekrar aykırı görünür.
    Kayan nokta gürültüsü için göreli küçük bir tolerans kullanılır.
    """
    m = pd.Series(train_mask, index=df.index).astype(bool)
    out = {}
    for c in df.select_dtypes("number").columns:
        tr = df.loc[m, c].dropna().astype(float)
        q1, q3 = tr.quantile(0.25), tr.quantile(0.75)
        lo, hi = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
        eps = 1e-9 * (abs(hi) + abs(lo) + 1.0)
        x = df[c].dropna().astype(float)
        out[c] = int(((x < lo - eps) | (x > hi + eps)).sum())
    return pd.Series(out)
