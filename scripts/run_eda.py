"""Kullanım: python scripts/run_eda.py --table DATA/interim/features_raw.parquet [--tag raw]"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, ".")
from src.analysis import statistics as st
from src.visualization import eda_plots as P

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="raw")
a = ap.parse_args()

df = pd.read_parquet(a.table)
T, F = "outputs/tables/", "outputs/figures/"
KEY = ["target", "acc_mean", "pct_best", "pct_blunder", "cp_loss_mean", "weighted_loss",
       "eval_volatility", "time_mean_per_move", "num_plies", "opp_acc_mean"]

st.attribute_types(df).to_csv(f"{T}stats_{a.tag}_attribute_types.csv")
st.describe_numeric(df).to_csv(f"{T}stats_{a.tag}_describe.csv")
corr, cov = st.correlation_tables(df)
corr.to_csv(f"{T}stats_{a.tag}_corr.csv"); cov.to_csv(f"{T}stats_{a.tag}_cov.csv")
audit = st.data_audit(df)
audit["columns"].to_csv(f"{T}stats_{a.tag}_audit.csv")
chi = pd.DataFrame([{"a": x, "b": y, **st.chi_square_cramers_v(df, x, y)}
                    for x, y in [("eco_family", "time_class"), ("result", "time_class"),
                                 ("termination", "time_class")]])
chi.to_csv(f"{T}stats_{a.tag}_chi_square.csv", index=False)
print("satir:", audit["rows"], "| tekrarlanan satir:", audit["duplicate_rows"])
print(chi.round(4).to_string())
print("ağırlıklı ort. acc_mean (num_plies ağırlığı):",
      round(st.weighted_mean(df.dropna(subset=["acc_mean"]), "acc_mean", "num_plies"), 3))

P.hist_grid(df, f"{F}eda_{a.tag}_hist.png", KEY)
P.boxplot_grid(df, f"{F}eda_{a.tag}_box.png", KEY)
P.qq_grid(df, f"{F}eda_{a.tag}_qq.png", KEY[:6])
P.corr_heatmap(df, f"{F}eda_{a.tag}_corr.png", KEY)
P.scatter_matrix(df, f"{F}eda_{a.tag}_scatter_matrix.png", ["target", "acc_mean", "pct_blunder", "cp_loss_mean", "weighted_loss"])
P.parallel_coords(df, f"{F}eda_{a.tag}_parallel.png", [c for c in KEY if c != "time_mean_per_move"])
P.treemap_openings(df, f"{F}eda_{a.tag}_treemap.png")
P.bar_time_class(df, f"{F}eda_{a.tag}_timeclass.png")
P.missing_chart(df, f"{F}eda_{a.tag}_missing.png")
print("grafikler:", F)
