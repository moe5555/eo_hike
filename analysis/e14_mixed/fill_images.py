"""Refetch the offered tiles evicted by the cache cap during the e14/e15 batch and add them to the image table
(data/sheet/e12_l1_images.parquet) in chunks, so that brightness (prediction 189) is read on every offer, not on what was left.

    .venv/bin/python analysis/e14_mixed/fill_images.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "analysis" / "e12"), str(ROOT)]
import readouts as E12  # noqa: E402
from data.landsat1_store import Landsat1TileStore  # noqa: E402

CONDS = ["e12_l1_two_top4", "e12_l1_null", "e14_l1_two_top4_mixed", "e14_l1_null_mixed", "e15_l1_two_top4_abs", "e15_l1_null_abs"]
keys = set()
for c in CONDS:
    for s in range(4):
        x = pd.read_parquet(ROOT / "runs" / "landsat1" / f"{c}_s{s}" / "candidates.parquet", columns=["step", "tile_idx"])
        keys |= set(x[x.step >= 50].tile_idx.astype(int))
have = set(pd.read_parquet(E12.CACHE / "e12_l1_images.parquet").tile_idx.astype(int))
todo = sorted(keys - have)
print(f"{len(keys)} offered, {len(todo)} to fetch", flush=True)
st = Landsat1TileStore()
failed = []
for i in range(0, len(todo), 2000):
    ch = todo[i:i + 2000]
    failed += st.fetch_all(ch, desc=f"chunk {i // 2000}")
    E12.image_tables([k for k in ch if k not in set(failed)])
    print(f"chunk {i // 2000} done, {len(failed)} failed so far", flush=True)
left = sorted(keys - set(pd.read_parquet(E12.CACHE / "e12_l1_images.parquet").tile_idx.astype(int)))
print(f"done: {len(left)} offered tiles still without an image row; failed fetches {len(failed)}", flush=True)
