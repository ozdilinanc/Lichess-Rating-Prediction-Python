"""İşlenmiş veri setinin yeniden analizi ve görselleştirilmesi (ödev 6.2, madde 9-10).

Ham tablo ile DATA/processed/features_processed.parquet (nihai Deney II hattının çıktısı)
karşılaştırılır: hangi sütunlar kaldı/eklendi, çarpıklık ve aykırı sayısı nasıl değişti.
Kullanım: python scripts/run_eda_processed.py
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.analysis import statistics as st
from src.visualization import eda_plots as P

T, F = "outputs/tables/", "outputs/figures/"
raw = pd.read_parquet("DATA/interim/features_raw.parquet")
proc = pd.read_parquet("DATA/processed/features_processed.parquet")
feat = proc.drop(columns=["player", "split"])

st.describe_numeric(feat).to_csv(f"{T}stats_proc_describe.csv")
st.data_audit(feat)["columns"].to_csv(f"{T}stats_proc_audit.csv")
corr, _ = st.correlation_tables(feat)
corr.to_csv(f"{T}stats_proc_corr.csv")

num_raw = raw.select_dtypes("number").drop(columns=["target"]).columns
kept = [c for c in num_raw if c in feat.columns]
dropped = [c for c in num_raw if c not in feat.columns]
added = [c for c in feat.columns if c not in raw.columns]
print("korelasyon filtresiyle atılan:", dropped)
print("eklenen:", added)


def iqr_out(s):
    q1, q3 = s.quantile([0.25, 0.75])
    i = q3 - q1
    return int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum())


after_out = st.iqr_outliers_train_bounds(feat[kept], proc["split"].eq("train").values)


rows = []
for c in kept:
    r, p = raw[c], feat[c]
    rows.append({"sütun": c, "ham_eksik": int(r.isna().sum()), "işlenmiş_eksik": int(p.isna().sum()),
                 "ham_çarpıklık": float(r.skew()), "işlenmiş_çarpıklık": float(p.skew()),
                 "ham_aykırı_iqr": iqr_out(r.dropna()), "işlenmiş_aykırı_iqr": int(after_out[c]),
                 "ham_ort": float(r.mean()), "işlenmiş_ort": float(p.mean()), "işlenmiş_std": float(p.std()),
                 "hedefle_r_ham": float(raw[[c, "target"]].corr().iloc[0, 1]),
                 "hedefle_r_işlenmiş": float(feat[[c, "target"]].corr().iloc[0, 1])})
cmp = pd.DataFrame(rows)
cmp.to_csv(f"{T}proc_vs_raw.csv", index=False)
print(cmp.round(3).to_string(index=False))
print("eco_rating ile hedef r:", round(feat[["eco_rating", "target"]].corr().iloc[0, 1], 3),
      "| ham eco_family kodu ile:", "-")

KEY = [c for c in ["target", "acc_mean", "pct_best", "pct_blunder", "cp_loss_mean", "eval_volatility",
                   "time_mean_per_move", "num_plies", "opp_acc_mean", "eco_rating"] if c in feat.columns]
P.hist_grid(feat, f"{F}eda_proc_hist.png", KEY)
P.boxplot_grid(feat, f"{F}eda_proc_box.png", KEY)
P.corr_heatmap(feat, f"{F}eda_proc_corr.png", KEY)
# veri kalitesi tablosundaki aykırı satırını aynı yöntemle güncelle (run_deney2_final.py ile aynı hesap)
q = pd.read_csv(f"{T}data_quality_d2.csv")
i = q.index[q.iloc[:, 0].str.startswith("IQR")][0]
q.iloc[i, 2] = int(st.iqr_outliers_train_bounds(feat[[c for c in raw.columns if c in feat.columns and c != "target"
                                                      and pd.api.types.is_numeric_dtype(feat[c]) and not c.startswith(("missingindicator", "eco_rating"))]],
                                                proc["split"].eq("train").values).sum())
q.iloc[i, 3] = "IQR 1,5 kırpma, sınırlar eğitimden. Sonra: kırpılan sütunlarda 0; kalan sayı IQR = 0 olduğu için bilerek kırpılmayan loss_end ve time_pressure_share'den"
q.to_csv(f"{T}data_quality_d2.csv", index=False)
print(q.to_string(index=False))
pd.Series({"atılan": ", ".join(dropped), "eklenen": ", ".join(added)}).to_csv(f"{T}proc_columns.csv")
print("grafikler:", F)
