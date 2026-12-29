"""Açılışın "tipik rating"i: yumuşatılmış (smoothing) hedef kodlama (target encoding).

Her açılış (ECO) için eğitimdeki ortalama rating, az oynanan açılışlarda genel ortalamaya
doğru çekilir:  enc = (n*ort_acilis + s*genel) / (n + s).
Sızıntı önlemi: (1) yalnızca eğitim verisinden öğrenilir; (2) eğitim satırlarının kendi kodu
`fit_transform_oof` ile "katlanmış" (out-of-fold) üretilir, yani bir satırın kendi hedefi
kendi özelliğine girmez.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


class OpeningRatingEncoder:
    def __init__(self, smoothing: float = 20.0, col: str = "eco"):
        self.smoothing, self.col = smoothing, col

    def fit(self, df_train: pd.DataFrame):
        self.global_ = float(df_train["target"].mean())
        g = df_train.groupby(self.col)["target"].agg(["size", "mean"])
        self.map_ = ((g["size"] * g["mean"] + self.smoothing * self.global_) / (g["size"] + self.smoothing)).to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Hedef sütunu gerekmez; görülmemiş açılış genel ortalamayı alır."""
        return df[self.col].map(self.map_).fillna(self.global_).to_numpy(dtype=float)

    def fit_transform_oof(self, df_train: pd.DataFrame, n_splits: int = 5, group_col: str = "player") -> np.ndarray:
        """Eğitim satırları için katlanmış kodlama (oyuncu gruplu), sonra tüm eğitimde fit eder."""
        out = np.zeros(len(df_train))
        for tr, va in GroupKFold(n_splits=n_splits).split(df_train, groups=df_train[group_col]):
            sub = OpeningRatingEncoder(self.smoothing, self.col).fit(df_train.iloc[tr])
            out[va] = sub.transform(df_train.iloc[va])
        self.fit(df_train)
        return out


from src.preprocessing._base import FrameTransformer   # noqa: E402


class OpeningTargetEncoder(FrameTransformer):
    """sklearn Pipeline adımı ("encode_opening"): `eco` -> `eco_rating`, `player` atılır.

    fit_transform (eğitim): oyuncu gruplu out-of-fold kodlama; fit sonrası transform (test):
    tüm eğitimden öğrenilen harita. Yalnızca eğitim hedefi kullanılır (sızıntı yok).
    """

    def __init__(self, smoothing: float = 20.0, n_splits: int = 5):
        self.smoothing, self.n_splits = smoothing, n_splits

    def _with_target(self, X, y):
        return X.assign(target=np.asarray(y, dtype=float))

    def _fit(self, X, y):
        self.enc_ = OpeningRatingEncoder(self.smoothing).fit(self._with_target(X, y))
        self.out_columns_ = [c for c in X.columns if c not in ("eco", "player")] + ["eco_rating"]

    def _transform(self, X):
        return X.drop(columns=["eco", "player"]).assign(eco_rating=self.enc_.transform(X))

    def fit_transform(self, X, y=None, **kw):
        X = self._frame(X)
        self.fit(X, y)
        oof = OpeningRatingEncoder(self.smoothing).fit_transform_oof(
            self._with_target(X, y).reset_index(drop=True), n_splits=self.n_splits)
        return X.drop(columns=["eco", "player"]).assign(eco_rating=oof)
