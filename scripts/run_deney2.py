"""Deney II + adım adım deney merdiveni. Kullanım: python scripts/run_deney2.py --table DATA/interim/features_raw.parquet"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.analysis.statistics import data_audit
from src.data.split import player_split
from src.models.experiment import run_experiment
from src.models.pipelines import (CONT_COLS, build_preprocessor, model_feature_cols, run_ablation)
from src.visualization import result_plots as R

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="d2")
a = ap.parse_args()
T, F = "outputs/tables/", "outputs/figures/"

df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)

FULL = ["encode", "impute", "outliers", "scale", "bin", "select_corr", "select_importance", "pca"]
REC = ["encode", "impute", "outliers", "scale", "select_corr"]   # Deney II (önerilen): bilgi atmayan adımlar
LADDER = [("1 Ham (Deney I)", []),
          ("2 Doldurma+kodlama", ["encode", "impute"], {"impute_indicator": False}),
          ("3 +eksiklik göstergesi", ["encode", "impute"]),
          ("4 +aykırı değer (IQR)", ["encode", "impute", "outliers"]),
          ("5 +normalizasyon (z-score)", ["encode", "impute", "outliers", "scale"]),
          ("6 +korelasyon filtresi (Deney II önerilen)", REC),
          ("7 +ayrıklaştırma", REC + ["bin"]),
          ("8 +RF önemi ile seçim", REC + ["bin", "select_importance"]),
          ("9 +PCA (Deney II tam)", FULL)]
t0 = time.time()
res = run_ablation(tr, te, LADDER, cv=False)
res.to_csv(f"{T}ablation_ladder_{a.tag}_v2.csv", index=False)
print(res[["name", "mae", "rmse", "r2", "train_seconds", "n_features"]].round(3).to_string(index=False))
print("merdiven süresi: %.0f sn" % (time.time() - t0))
R.compare_bars(res, f"{F}{a.tag}_ladder.png", "Adım adım ön işleme: MAE ve RMSE (düşük iyi)")

# Deney II (önerilen) detaylı: CV + grafikler
cols = model_feature_cols(df)
r = run_experiment("Deney II (önerilen)", tr, te, build_preprocessor(REC), cols, cv=True, return_model=True)
pred, pipe = r.pop("_pred"), r.pop("_pipe")
pd.DataFrame([r]).to_csv(f"{T}deney2_results_{a.tag}.csv", index=False)
print("Deney II önerilen:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
R.pred_vs_actual(te["target"], pred, f"{F}{a.tag}_pred_vs_actual.png", "Deney II (önerilen): gerçek ve tahmin")
R.residual_hist(te["target"], pred, f"{F}{a.tag}_residuals.png", "Deney II (önerilen): hata dağılımı")
# İşlenmiş veri seti ve veri kalitesi tablosu: scripts/run_deney2_final.py (CV ile seçilen nihai hat için)

# Deney II (tam: ödevdeki bütün adımlar) için de CV (raporlama)
rf = run_experiment("Deney II (tam)", tr, te, build_preprocessor(FULL), cols, cv=True)
pd.DataFrame([rf]).to_csv(f"{T}deney2_full_{a.tag}.csv", index=False)
print("Deney II tam:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rf.items()})
