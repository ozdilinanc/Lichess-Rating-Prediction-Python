"""Sunum ve rapor için tüm sonuç tablolarını tek JSON'da toplar: reports/results.json"""
import json
import os
import re

import pandas as pd

T = "outputs/tables/"


def rd(name):
    p = T + name
    return pd.read_csv(p) if os.path.exists(p) else None


def recs(df):
    return None if df is None else json.loads(df.to_json(orient="records", force_ascii=False))


out = {}
log = open("DATA/interim/sampling.log", encoding="utf-8", errors="replace").read().strip().splitlines()[-1]
nums = re.findall(r"(\d+(?:\.\d+)?)", log)
out["sampling"] = {"read": int(nums[0]), "with_eval": int(nums[1]), "qualified": int(nums[2]),
                   "sample": int(nums[3]), "share_pct": float(nums[4]), "seconds": int(nums[5])}
out["deney1"] = recs(rd("deney1_results_d1.csv"))[0]
lad = rd("ablation_ladder_d2_v2.csv")
out["ladder"] = recs(lad if lad is not None else rd("ablation_ladder_d2.csv"))
out["deney2"] = recs(rd("deney2_results_d2.csv"))              # önerilen (CV'li)
out["deney2_candidates"] = recs(rd("deney2_candidates_d2.csv"))  # önerilen vs + açılış kodlaması
out["deney2_final"] = recs(rd("deney2_final_d2.csv"))
out["deney2_full"] = recs(rd("deney2_full_d2.csv"))            # CV ile seçilen nihai hat
out["scale"] = recs(rd("scale_s300.csv"))
out["x_knn"] = recs(rd("similarity_knn_outlier.csv"))
out["proc_vs_raw"] = recs(rd("proc_vs_raw.csv"))
out["proc_columns"] = json.loads(rd("proc_columns.csv").to_json(orient="values", force_ascii=False)) if rd("proc_columns.csv") is not None else None
out["quality"] = recs(rd("data_quality_d2.csv"))
for g in ("doldurma", "olcekleme", "aykiri", "kutulama", "secim"):
    out["cmp_" + g] = recs(rd(f"compare_{g}_cmp.csv"))
out["x_opening"] = recs(rd("extra_opening_x.csv"))
out["x_timeclass"] = recs(rd("extra_per_timeclass_x.csv"))
out["x_learning"] = recs(rd("extra_learning_curve_x.csv"))
out["similarity"] = recs(rd("similarity_separation.csv"))
d = rd("stats_raw_describe.csv")
out["describe"] = json.loads(d.rename(columns={d.columns[0]: "col"}).to_json(orient="records", force_ascii=False))
a = rd("stats_raw_audit.csv")
out["audit"] = json.loads(a.rename(columns={a.columns[0]: "col"}).to_json(orient="records", force_ascii=False))
out["chi"] = recs(rd("stats_raw_chi_square.csv"))
corr = rd("stats_raw_corr.csv")
out["corr_target"] = json.loads(corr.set_index(corr.columns[0])["target"].round(3).to_json())
os.makedirs("reports", exist_ok=True)
json.dump(out, open("reports/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("reports/results.json yazıldı; anahtarlar:", list(out))
