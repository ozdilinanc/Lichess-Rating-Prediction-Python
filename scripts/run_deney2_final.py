"""Deney II nihai: önerilen hat ile (+ açılış hedef kodlaması) arasında CV'ye göre seçim.

Seçim TEST setine bakılarak değil, eğitim içi 5 katlı oyuncu gruplu CV MAE'sine göre yapılır
(test seti yalnızca raporlama içindir). Seçilen hat için: grafikler, işlenmiş veri seti,
veri kalitesi tablosu. Kullanım:
    python scripts/run_deney2_final.py --table DATA/interim/features_raw.parquet
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, ".")
from src.analysis.statistics import data_audit, iqr_outliers_train_bounds
from src.data.split import player_split
from src.models.experiment import run_experiment
from src.models.pipelines import CONT_COLS, build_preprocessor, model_feature_cols
from src.visualization import result_plots as R

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="d2")
a = ap.parse_args()
T, F = "outputs/tables/", "outputs/figures/"

df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)
REC = ["encode", "impute", "outliers", "scale", "select_corr"]
REC_OP = ["encode_opening"] + REC

prev = pd.read_csv(f"{T}deney2_results_{a.tag}.csv")          # önerilen (CV'li), run_deney2.py çıktısı
rec = prev.iloc[0].to_dict()
op = run_experiment("Deney II (önerilen + açılış kodlaması)", tr, te, build_preprocessor(REC_OP),
                    model_feature_cols(tr, REC_OP), cv=True, return_model=True)
pred_op, _ = op.pop("_pred"), op.pop("_pipe")
both = pd.DataFrame([rec, op])
both.to_csv(f"{T}deney2_candidates_{a.tag}.csv", index=False)
print(both[["name", "mae", "rmse", "r2", "cv_mae_mean", "cv_mae_std", "n_features"]].round(3).to_string(index=False))

# merdivene ek satır
lad = pd.read_csv(f"{T}ablation_ladder_{a.tag}_v2.csv")
row = {**op, "name": "10 önerilen + açılış hedef kodlaması", "steps": "+".join(REC_OP)}
lad = pd.concat([lad[~lad["name"].str.startswith("10 ")], pd.DataFrame([row])], ignore_index=True)
lad.to_csv(f"{T}ablation_ladder_{a.tag}_v2.csv", index=False)
R.compare_bars(lad, f"{F}{a.tag}_ladder.png", "Adım adım ön işleme: MAE ve RMSE (düşük iyi)")

use_op = op["cv_mae_mean"] < rec["cv_mae_mean"]
steps = REC_OP if use_op else REC
final = op if use_op else rec
final = {**final, "name": "Deney II (nihai)", "steps": "+".join(steps)}
pd.DataFrame([final]).to_csv(f"{T}deney2_final_{a.tag}.csv", index=False)
print("seçilen (CV'ye göre):", final["steps"], "| test MAE %.2f" % final["mae"])

cols = model_feature_cols(tr, steps)
if use_op:
    R.pred_vs_actual(te["target"], pred_op, f"{F}{a.tag}_pred_vs_actual.png", "Deney II (nihai): gerçek ve tahmin")
    R.residual_hist(te["target"], pred_op, f"{F}{a.tag}_residuals.png", "Deney II (nihai): hata dağılımı")

# İşlenmiş veri seti ve veri kalitesi tablosu (seçilen hat)
pre = build_preprocessor(steps)
Xtr = pre.fit_transform(tr[cols], tr["target"])
Xte = pre.transform(te[cols])
proc = pd.concat([Xtr.assign(target=tr["target"].values, player=tr["player"].values, split="train"),
                  Xte.assign(target=te["target"].values, player=te["player"].values, split="test")])
os.makedirs("DATA/processed", exist_ok=True)
out_p = "DATA/processed/features_processed.parquet"
proc.to_parquet(out_p, index=False)
feat = proc.drop(columns=["target", "player", "split"])
before = data_audit(df[CONT_COLS])
after = data_audit(feat[[c for c in CONT_COLS if c in feat.columns]])
mb = lambda p: os.path.getsize(p) / 1e6
n_ind = sum(c.startswith("missingindicator") for c in feat.columns)
qual = pd.DataFrame([
    ["Satır sayısı (eğitim+test)", len(df), len(proc), "satır silinmedi; oyuncu bazlı ayrım korundu"],
    ["Model girdi sütunu", len(raw := [c for c in df.columns if c not in ("game_id", "player", "target", "opening")]),
     feat.shape[1], f"one-hot (+), eksiklik göstergesi (+{n_ind}), korelasyon filtresi (-)"
     + (", açılış hedef kodlaması (eco -> eco_rating)" if use_op else "")],
    ["Eksik değer (sürekli sütunlar)", int(before["columns"]["missing"].sum()),
     int(after["columns"]["missing"].sum()), "medyan doldurma (eğitim medyanı) + eksiklik göstergesi"],
    ["IQR aykırı değer (sürekli sütunlar)", int(before["columns"]["outliers_iqr"].sum()),
     int(iqr_outliers_train_bounds(feat[[c for c in CONT_COLS if c in feat.columns]], proc["split"].eq("train").values).sum()),
     "IQR 1,5 kırpma, sınırlar eğitimden. Sonra: kırpılan sütunlarda 0; kalan sayı IQR = 0 olduğu için bilerek kırpılmayan loss_end ve time_pressure_share'den"],
    ["Tekrarlanan kayıt", before["duplicate_rows"], int(proc.drop(columns=["split"]).duplicated().sum()),
     "(oyun, oyuncu) tekrarı yok; sonra: aynı değerlere düşen satırlar"],
    ["Dosya boyutu (MB, parquet)", round(mb(a.table), 2), round(mb(out_p), 2), "sütun değişimi ve ölçekleme"],
], columns=["Özellik", "Ön işleme öncesi", "Ön işleme sonrası", "Hangi yöntem"])
qual.to_csv(f"{T}data_quality_{a.tag}.csv", index=False)
print(qual.to_string(index=False))
