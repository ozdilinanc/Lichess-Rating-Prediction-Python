"""Ölçeklendirme deneyi: daha büyük örnekte (ör. 300 bin oyun) Deney I ve Deney II (nihai).

Aynı model, aynı ayrım kuralı (oyuncu bazlı %80/%20, seed 42), aynı ölçütler.
Deney II adımları outputs/tables/deney2_final_d2.csv'den okunur (100 bin oyunda CV ile seçilen hat).
Kullanım: python scripts/run_scale.py --table DATA/interim/features_300k.parquet --tag s300
"""
import argparse
import sys
import time

import pandas as pd

sys.path.insert(0, ".")
from src.data.split import player_split
from src.models.pipelines import run_ablation

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--tag", default="s300")
a = ap.parse_args()
T = "outputs/tables/"

df = pd.read_parquet(a.table)
tr, te = player_split(df, 0.2, 42)
steps = pd.read_csv(f"{T}deney2_final_d2.csv")["steps"].iloc[0].split("+")
print("satır:", len(df), "| oyuncu:", df["player"].nunique(), "| eğitim:", len(tr), "| test:", len(te))
print("Deney II adımları:", steps)
t0 = time.time()
res = run_ablation(tr, te, [("Deney I (ham)", []), ("Deney II (nihai)", steps)], cv=False)
res.insert(1, "n_games", df["game_id"].nunique())
res.to_csv(f"{T}scale_{a.tag}.csv", index=False)
print(res[["name", "n_games", "n_train", "mae", "rmse", "r2", "train_seconds", "n_features"]].round(3).to_string(index=False))
print("süre: %.0f sn" % (time.time() - t0))
