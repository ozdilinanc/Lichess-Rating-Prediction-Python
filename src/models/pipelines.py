"""Deney II boru hatları: ön işleme adımlarını sabit sırayla birleştirir.

Sıra: encode_opening -> encode -> impute -> outliers -> scale -> bin -> select_* -> pca.
Tüm adımlar sklearn Pipeline içindedir, yalnızca eğitim verisine fit edilir (sızıntı yok).
Sürekli sütunlara uygulanan adımlar (impute/outliers/scale/bin) one-hot sütunlarına dokunmaz;
aksi halde IQR kırpması nadir bir kategoriyi (hep 0) yok ederdi.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features.opening_encoding import OpeningTargetEncoder
from src.models.experiment import run_experiment
from src.preprocessing.cleaning import OutlierHandler, make_imputer
from src.preprocessing.discretize import Binner
from src.preprocessing.minimal import minimal_prep_pair, raw_feature_cols
from src.preprocessing.reduction import make_pca
from src.preprocessing.scaling import make_scaler
from src.preprocessing.selection import CorrelationFilter, ForwardSelector, ImportanceSelector

CAT_COLS = ["time_class", "result", "termination", "eco_family", "color"]
CONT_COLS = ["time_control_base", "time_increment", "num_plies", "eval_volatility",
             "pct_best", "pct_excellent", "pct_good", "pct_inaccuracy", "pct_mistake", "pct_blunder",
             "acc_mean", "acc_median", "acc_harmonic", "cp_loss_mean", "cp_loss_median",
             "weighted_loss", "blunders_when_ahead", "loss_opening", "loss_middle", "loss_end",
             "time_mean_per_move", "time_pressure_share", "opp_pct_best", "opp_pct_blunder",
             "opp_acc_mean", "opp_cp_loss_mean"]
BIN_COLS = ["time_mean_per_move", "num_plies", "eval_volatility"]
ORDER = ["encode_opening", "encode", "impute", "outliers", "scale", "bin", "select_corr",
         "select_importance", "select_forward", "pca"]

DEFAULTS = {"impute_kind": "median", "impute_indicator": True, "outlier_method": "iqr", "outlier_factor": 1.5,
            "scaler_kind": "zscore", "bin_kind": "frequency", "bin_n": 5, "bin_smooth": "mean",
            "bin_cols": BIN_COLS, "corr_threshold": 0.9, "importance_k": 15, "forward_k": 10,
            "pca_variance": 0.95, "opening_smoothing": 20.0}


def model_feature_cols(df: pd.DataFrame, steps=()) -> list:
    """Deney II'nin ham girdi sütunları (encode adımı kategorikleri kendisi çevirir).

    `encode_opening` adımı varsa `eco` (kodlanacak) ve `player` (out-of-fold grupları) eklenir;
    adım bu iki sütunu `eco_rating` ile değiştirir, modele ulaşmazlar.
    """
    extra = ["eco", "player"] if "encode_opening" in steps else []
    return [c for c in CAT_COLS + CONT_COLS + extra if c in df.columns]


def _on(name, transformer, cols):
    ct = ColumnTransformer([(name, transformer, cols)], remainder="passthrough",
                           verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_preprocessor(steps: list, params: dict | None = None) -> Pipeline:
    """İstenen adımları sabit sırada birleştirir; `params` varsayılanları ezer."""
    p = {**DEFAULTS, **(params or {})}
    makers = {
        "encode_opening": lambda: OpeningTargetEncoder(p["opening_smoothing"]),
        "encode": lambda: _on("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        "impute": lambda: _on("num", make_imputer(p["impute_kind"], p["impute_indicator"]), CONT_COLS),
        "outliers": lambda: _on("num", OutlierHandler(p["outlier_method"], p["outlier_factor"]), CONT_COLS),
        "scale": lambda: _on("num", make_scaler(p["scaler_kind"]), CONT_COLS),
        "bin": lambda: _on("num", Binner(p["bin_kind"], p["bin_n"], p["bin_smooth"]), list(p["bin_cols"])),
        "select_corr": lambda: CorrelationFilter(p["corr_threshold"]),
        "select_importance": lambda: ImportanceSelector(p["importance_k"]),
        "select_forward": lambda: ForwardSelector(p["forward_k"]),
        "pca": lambda: make_pca(p["pca_variance"]),
    }
    unknown = set(steps) - set(ORDER)
    if unknown:
        raise ValueError(f"bilinmeyen adım: {sorted(unknown)}")
    return Pipeline([(s, makers[s]()) for s in ORDER if s in steps])


def run_ablation(df_train, df_test, ladder, params=None, cv=False) -> pd.DataFrame:
    """Kümülatif deney merdiveni: ladder = [(ad, [adımlar]), ...].

    Satır (ad, adımlar) ya da (ad, adımlar, parametreler) olabilir.
    Boş adım listesi = Deney I (yalnızca zorunlu minimum düzenleme, `minimal_prep`).
    Diğer satırlar `build_preprocessor(adımlar)` ile aynı model/ayrım/ölçütlerle çalışır.
    """
    rows = []
    for item in ladder:
        name, steps = item[0], item[1]
        row_params = {**(params or {}), **(item[2] if len(item) > 2 else {})}   # satıra özel parametre
        if not steps:
            cols = raw_feature_cols(df_train)
            tr, te = minimal_prep_pair(df_train, df_test, cols)
            r = run_experiment(name, tr, te, None, cols, cv=cv)
        else:
            cols = model_feature_cols(df_train, steps)
            r = run_experiment(name, df_train, df_test, build_preprocessor(steps, row_params), cols, cv=cv)
        r["steps"] = "+".join(steps) or "minimal"
        rows.append(r)
    return pd.DataFrame(rows)
