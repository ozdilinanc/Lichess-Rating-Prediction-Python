"""Kullanım: python scripts/run_similarity.py --table DATA/interim/features_raw.parquet [--n 1000]"""
import argparse
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

sys.path.insert(0, ".")
from src.analysis.similarity import (distance_matrix, gower_matrix, hamming_jaccard_binary,
                                     knn_outlier_scores)
from src.visualization import style as S

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--n", type=int, default=1000)
a = ap.parse_args()
S.apply()

df = pd.read_parquet(a.table).dropna(subset=["acc_mean", "time_mean_per_move"])
d = df.sample(a.n, random_state=42).sort_values("target").reset_index(drop=True)
band = pd.qcut(d["target"], 4, labels=False).to_numpy()

NUM = ["acc_mean", "pct_best", "pct_blunder", "cp_loss_mean", "weighted_loss",
       "eval_volatility", "time_mean_per_move", "num_plies", "opp_acc_mean"]
raw = d[NUM].to_numpy(float)
z = (raw - raw.mean(0)) / raw.std(0)

same = band[:, None] == band[None, :]
off = ~np.eye(len(d), dtype=bool)


def separation(D):
    """Aynı rating çeyreğindeki çiftlerin ortalama uzaklığı / farklı çeyrekteki çiftlerin."""
    within, between = D[same & off].mean(), D[~same].mean()
    return within, between, between / within


rows, mats = [], {}
for name, metric, p in [("euclidean", "euclidean", None), ("manhattan", "manhattan", None),
                        ("minkowski_p3", "minkowski", 3), ("supremum", "supremum", None),
                        ("cosine", "cosine", None)]:
    for scaling, X in (("ham", raw), ("z-score", z)):
        D = distance_matrix(X, metric, p)
        w, b, r = separation(D)
        rows.append({"olcut": name, "olcekleme": scaling, "ayni_ceyrek": w, "farkli_ceyrek": b, "ayrim_orani": r})
        mats[(name, scaling)] = D
G = gower_matrix(d[NUM + ["time_class", "eco_family", "result"]])
w, b, r = separation(G)
rows.append({"olcut": "gower (karma)", "olcekleme": "-", "ayni_ceyrek": w, "farkli_ceyrek": b, "ayrim_orani": r})
res = pd.DataFrame(rows)
res.to_csv("outputs/tables/similarity_separation.csv", index=False)
print(res.round(3).to_string(index=False))

bin_df = pd.DataFrame({"blunder_var": d.pct_blunder > 0, "zaman_baskisi_var": d.time_pressure_share > 0,
                       "kazandi": d.result == "win", "beyaz": d.color == "white"})
H, J = hamming_jaccard_binary(bin_df)
print("Hamming ort.: %.3f | Jaccard benzerliği ort.: %.3f" % (H[off].mean(), J[off].mean()))

sc = knn_outlier_scores(mats[("euclidean", "z-score")], k=5)
top = np.argsort(sc)[::-1][:20]
print("kNN aykırı skoru: en yüksek 20 satırın ort. rating:", round(d.loc[top, "target"].mean()),
      "| tüm örnek:", round(d.target.mean()))
pd.Series(sc).describe().to_csv("outputs/tables/similarity_knn_outlier.csv")

fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for ax, (title, D) in zip(axes.ravel(), [("Öklid (z-score)", mats[("euclidean", "z-score")]),
                                          ("Manhattan (z-score)", mats[("manhattan", "z-score")]),
                                          ("Kosinüs (z-score)", mats[("cosine", "z-score")]),
                                          ("Gower (karma)", G)]):
    im = ax.imshow(D, cmap=S.SEQ_CMAP, aspect="auto")
    ax.set_title(title); ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle("Uzaklık matrisleri (satırlar/sütunlar rating'e göre sıralı, koyu = uzak)", fontsize=11)
fig.tight_layout(); fig.savefig("outputs/figures/similarity_matrices.png", dpi=140)
print("kaydedildi: outputs/figures/similarity_matrices.png")
