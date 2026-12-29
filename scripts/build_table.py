"""Kullanım: python scripts/build_table.py --pgn DATA/interim/sample_100k.pgn --out DATA/interim/features_raw.parquet"""
import argparse
import sys
import time

sys.path.insert(0, ".")
from src.features.game_features import build_table

ap = argparse.ArgumentParser()
ap.add_argument("--pgn", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
df = build_table(a.pgn)
df.to_parquet(a.out, index=False)
print("tablo:", df.shape, "| süre: %.0f sn" % (time.time() - t0))
