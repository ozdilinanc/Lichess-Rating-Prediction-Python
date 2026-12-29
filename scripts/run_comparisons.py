"""Yöntem karşılaştırmaları. Kullanım: python scripts/run_comparisons.py --table ... [--train-rows 30000]"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, ".")
from src.data.split import player_split
from src.models.pipelines import run_ablation

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--train-rows", type=int, default=30000)
ap.add_argument("--tag", default="cmp")
a = ap.parse_args()

df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)
if len(tr) > a.train_rows:   # KNN doldurma O(n^2): karşılaştırmalar eğitim alt kümesinde, test tam
    tr = tr.sample(a.train_rows, random_state=42)
B = ["encode", "impute"]
groups = {
    "doldurma": [(f"doldurma={k}", B, {"impute_kind": k}) for k in ("mean", "median", "mode", "constant", "knn")],
    "olcekleme": [(f"ölçekleme={k}", B + ["scale"], {"scaler_kind": k}) for k in ("minmax", "zscore", "decimal", "mad")],
    "aykiri": [("aykırı=yok", B, {}), ("aykırı=IQR 1,5", B + ["outliers"], {"outlier_method": "iqr", "outlier_factor": 1.5}),
               ("aykırı=IQR 3", B + ["outliers"], {"outlier_method": "iqr", "outlier_factor": 3.0}),
               ("aykırı=Z-Score 3", B + ["outliers"], {"outlier_method": "zscore", "outlier_factor": 3.0})],
    "kutulama": [(f"kutu={k}/{s}", B + ["bin"], {"bin_kind": k, "bin_smooth": s})
                 for k in ("width", "frequency") for s in (None, "mean", "median", "boundary")],
    "secim": [("seçim=yok", B, {}), ("seçim=korelasyon 0,9", B + ["select_corr"], {}),
              ("seçim=RF önemi k=15", B + ["select_importance"], {"importance_k": 15}),
              ("seçim=ileri seçim k=10", B + ["select_forward"], {"forward_k": 10})],
}
for g, items in groups.items():
    out = []
    for name, steps, params in items:
        r = run_ablation(tr, te, [(name, steps)], params=params, cv=False)
        out.append(r)
    res = pd.concat(out)
    res.to_csv(f"outputs/tables/compare_{g}_{a.tag}.csv", index=False)
    print(f"\n== {g} ==")
    print(res[["name", "mae", "rmse", "r2", "train_seconds", "n_features"]].round(3).to_string(index=False))
