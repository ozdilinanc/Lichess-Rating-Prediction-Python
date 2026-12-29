"""Kullanım: python scripts/run_sampling.py --pgn DATA/raw/lichess_2019-12.pgn --k 100000 --out DATA/interim/sample_100k.pgn"""
import argparse
import sys
import time

sys.path.insert(0, ".")
from src.data.sampler import reservoir_sample, stream_qualifying_raw, write_pgn

ap = argparse.ArgumentParser()
ap.add_argument("--pgn", required=True)
ap.add_argument("--k", type=int, default=100_000)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

t0 = time.time()
stats = {"read": 0, "prefilter": 0, "qualified": 0}
sample = reservoir_sample(stream_qualifying_raw(a.pgn, stats), a.k, a.seed)
write_pgn(sample, a.out)
print("BİTTİ. okunan:", stats["read"], "| eval içeren:", stats["prefilter"],
      "| uygun:", stats["qualified"], "| örnek:", len(sample),
      "| uygun oranı: %.2f%%" % (100 * stats["qualified"] / max(stats["read"], 1)),
      "| süre: %.0f sn" % (time.time() - t0))
