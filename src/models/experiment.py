"""Deney çalıştırıcı: tüm deneylerde AYNI model ve AYNI ölçütler kullanılır.

Ödev kuralı: Deney I ve II'de aynı algoritma, aynı parametreler, aynı ayrım.
Veriden öğrenilen tüm işlemler (ölçekleme, doldurma, seçim, PCA...) `preprocessor`
içinde olup yalnızca eğitim verisine fit edilir (pipeline sayesinde).
"""
import time

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


def make_model() -> RandomForestRegressor:
    """Sabit Random Forest yapılandırması (tüm deneylerde aynı)."""
    return RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=2,
                                 random_state=42, n_jobs=-1)


def _pipe(preprocessor):
    return Pipeline([("prep", clone(preprocessor) if preprocessor is not None else "passthrough"),
                     ("model", make_model())])


def run_experiment(name, df_train, df_test, preprocessor, feature_cols, cv=True, cv_folds=5,
                   return_model=False) -> dict:
    """Eğitir, test setinde MAE/MSE/RMSE/R2 ölçer; isteğe bağlı oyuncu gruplu CV."""
    Xtr, ytr = df_train[feature_cols], df_train["target"]
    Xte, yte = df_test[feature_cols], df_test["target"]

    pipe = _pipe(preprocessor)
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    train_seconds = time.time() - t0
    pred = pipe.predict(Xte)
    mse = mean_squared_error(yte, pred)

    res = {"name": name, "mae": mean_absolute_error(yte, pred), "mse": mse,
           "rmse": float(np.sqrt(mse)), "r2": r2_score(yte, pred),
           "train_seconds": train_seconds, "n_train": len(df_train),
           "n_features": int(pipe.named_steps["model"].n_features_in_), "cv_mae_mean": np.nan, "cv_mae_std": np.nan}
    if return_model:   # grafikler için: test tahminleri ve eğitilmiş pipeline
        res["_pred"], res["_pipe"] = pred, pipe
    if cv:
        maes = []
        for tr, va in GroupKFold(n_splits=cv_folds).split(Xtr, ytr, groups=df_train["player"]):
            p = _pipe(preprocessor).fit(Xtr.iloc[tr], ytr.iloc[tr])
            maes.append(mean_absolute_error(ytr.iloc[va], p.predict(Xtr.iloc[va])))
        res["cv_mae_mean"], res["cv_mae_std"] = float(np.mean(maes)), float(np.std(maes))
    return res
