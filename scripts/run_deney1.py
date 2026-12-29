"""Deney I (baseline). Kullanım: python scripts/run_deney1.py --table DATA/interim/features_raw.parquet"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, ".")
from src.data.split import player_split
from src.models.experiment import run_experiment
from src.preprocessing.minimal import minimal_prep_pair, raw_feature_cols
from src.visualization import result_plots as R

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="d1")
a = ap.parse_args()

df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)
cols = raw_feature_cols(df)
print("Deney I minimal düzenleme: kategorikler -> tamsayı kodu, NaN -> 0; kimlik/serbest metin hariç")
print("satır train/test:", len(tr), len(te), "| özellik sayısı:", len(cols))
tr_m, te_m = minimal_prep_pair(tr, te, cols)
r = run_experiment("Deney I (ham)", tr_m, te_m, None, cols, cv=True, return_model=True)
pred, pipe = r.pop("_pred"), r.pop("_pipe")
pd.DataFrame([r]).to_csv(f"outputs/tables/deney1_results_{a.tag}.csv", index=False)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
F = "outputs/figures/"
R.pred_vs_actual(te_m["target"], pred, f"{F}{a.tag}_pred_vs_actual.png", "Deney I: gerçek ve tahmin")
R.residual_hist(te_m["target"], pred, f"{F}{a.tag}_residuals.png", "Deney I: hata dağılımı")
imp = pipe.named_steps["model"].feature_importances_
R.importance_bar(cols, imp, f"{F}{a.tag}_importance.png", "Deney I: özellik önemi")
print("en önemli 8:", sorted(zip(cols, imp.round(3)), key=lambda t: -t[1])[:8])
