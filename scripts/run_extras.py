"""Ek deneyler. Kullanım: python scripts/run_extras.py --table DATA/interim/features_raw.parquet"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.split import player_split
from src.features.opening_encoding import OpeningRatingEncoder
from src.models.experiment import run_experiment
from src.models.pipelines import build_preprocessor, model_feature_cols, run_ablation
from src.visualization import style as S
from matplotlib import pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="x")
a = ap.parse_args()
T, F = "outputs/tables/", "outputs/figures/"
df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)
B = ["encode", "impute"]
cols = model_feature_cols(df)

# (a) açılış rating kodlayıcı: yalnızca ECO ailesi vs + açılışın tipik rating'i
enc = OpeningRatingEncoder(smoothing=20.0)
tr2, te2 = tr.copy(), te.copy()
tr2["eco_rating"] = enc.fit_transform_oof(tr)
te2["eco_rating"] = enc.transform(te)
ra = run_experiment("ECO ailesi (baz)", tr2, te2, build_preprocessor(B), cols, cv=False, return_model=True)
rb = run_experiment("+ açılışın tipik rating'i", tr2, te2, build_preprocessor(B), cols + ["eco_rating"], cv=False)
pred_base = ra.pop("_pred"); ra.pop("_pipe")
res_a = pd.DataFrame([ra, rb]); res_a.to_csv(f"{T}extra_opening_{a.tag}.csv", index=False)
print("== (a) açılış kodlayıcı ==")
print(res_a[["name", "mae", "rmse", "r2"]].round(3).to_string(index=False))

# (b) oyun türüne göre ayrı modeller vs tek model (aynı test satırları)
rows = []
for tc in sorted(te["time_class"].unique()):
    tr_c, te_c = tr[tr["time_class"] == tc], te[te["time_class"] == tc]
    if len(tr_c) < 300 or len(te_c) < 50:
        continue
    mask = (te["time_class"] == tc).to_numpy()
    single_mae = float(np.mean(np.abs(pred_base[mask] - te_c["target"].to_numpy())))
    rc = run_experiment(f"{tc} ayrı model", tr_c, te_c, build_preprocessor(B), cols, cv=False)
    rows.append({"time_class": tc, "n_train": len(tr_c), "n_test": len(te_c),
                 "mae_tek_model": single_mae, "mae_ayri_model": rc["mae"]})
res_b = pd.DataFrame(rows); res_b.to_csv(f"{T}extra_per_timeclass_{a.tag}.csv", index=False)
print("\n== (b) oyun türüne göre ayrı model ==")
print(res_b.round(2).to_string(index=False))

# (c) öğrenme eğrisi: Deney I ve Deney II (tam) için eğitim boyutu etkisi, sabit test
FULL = ["encode", "impute", "outliers", "scale", "select_corr"]   # Deney II (önerilen)
sizes = [n for n in (3000, 10000, 30000, 100000, 300000) if n < len(tr)] + [len(tr)]
rows = []
for n in sizes:
    sub = tr.sample(n, random_state=42) if n < len(tr) else tr
    r = run_ablation(sub, te, [("Deney I", []), ("Deney II (önerilen)", FULL)], cv=False)
    for _, x in r.iterrows():
        rows.append({"n_train": n, "deney": x["name"], "mae": x["mae"], "rmse": x["rmse"], "r2": x["r2"]})
res_c = pd.DataFrame(rows); res_c.to_csv(f"{T}extra_learning_curve_{a.tag}.csv", index=False)
print("\n== (c) öğrenme eğrisi ==")
print(res_c.round(3).to_string(index=False))
S.apply()
fig, ax = plt.subplots(figsize=(6, 4))
for color, (name, g) in zip(S.CATEGORICAL, res_c.groupby("deney")):
    ax.plot(g["n_train"], g["mae"], marker="o", color=color, label=name)
ax.set_xscale("log"); ax.set_xlabel("eğitim satırı sayısı"); ax.set_ylabel("test MAE (Elo)")
ax.set_title("Öğrenme eğrisi"); ax.legend()
fig.tight_layout(); fig.savefig(f"{F}extra_learning_curve_{a.tag}.png", dpi=140); plt.close(fig)

# (d) oyuncu düzeyinde tahmin: aynı oyuncunun aynı türdeki tahminlerinin ortalaması
t = te.assign(pred=pred_base)
g = t.groupby(["player", "time_class"]).agg(n=("pred", "size"), pred=("pred", "mean"), y=("target", "mean"))
multi = g[g["n"] >= 2]
if len(multi):
    print("\n== (d) oyuncu düzeyi == (≥2 oyunu olan oyuncu-tür çifti: %d)" % len(multi))
    sub = t.merge(multi.reset_index()[["player", "time_class"]], on=["player", "time_class"])
    print("tek oyun MAE: %.1f | oyuncu ortalaması MAE: %.1f" % (
        (sub["pred"] - sub["target"]).abs().mean(), (multi["pred"] - multi["y"]).abs().mean()))
else:
    print("\n== (d) oyuncu düzeyi == ≥2 oyunu olan oyuncu-tür çifti yok")
