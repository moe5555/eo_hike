"""Experiment 19 readout (notes/brief_embedding_navigation.md; predictions 221-226 on seed 0, 227-231 on seeds 1-3): the wanderer in the
embedding world, every seed 0-3 whose walk exists.

    .venv/bin/python analysis/e19_embed/readout.py     # -> notes/19_embed/results/walks.csv, taste.csv, runs.csv, shares.csv

Definitions (steps 51-999 unless named: the first steps after the warm-up at alpha_min, as e18):
- alpha_min step = a step whose offers were drawn at alpha_min (r_km = 15); top quarter = alpha at or above the walk's 75th percentile;
- km per step = great-circle distance from the tile left to the tile taken; within 100 km likewise;
- taste = mean over steps of (chosen - mean of the eight offered), for cloud, fill, stripe (max of the three seen bands), night;
- quirky tile = fill > 0.5 or cloud > 0.5 or night or stripe > 0.05 (prediction 223); the pool's share over the mapped tiles;
- run at alpha_min = a maximal run of consecutive alpha_min steps; "in runs of 5+" counts the steps inside runs of length >= 5;
- date gap = |date taken - date left| in days; 30 deg boxes = floor(lat/30), floor(lon/30) of the tiles taken, from step 0;
- cloud > 0.5 above alpha_min = the share of tiles taken more than half cloud that were taken on steps above alpha_min (prediction 228);
- interest shares at the choice = share_glance / share_grid / share_prog as logged (agent/eyes log_choice), mean over the steps named.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "landsat1"
EMBED = Path("/Volumes/Touro/MASat/embed")
OUT = ROOT / "notes" / "19_embed" / "results"
FROM, PLACE = 51, 5
WALKS = ("curious", "null", "argmax")  # argmax: e19b (predictions 232-236)
R_KM = 6371.0088


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def quirky(fill, cloud, stripe, night):
    return (np.nan_to_num(fill) > 0.5) | (np.nan_to_num(cloud) > 0.5) | (np.nan_to_num(stripe) > 0.05) | np.asarray(night, bool)


def runs_of(mask: np.ndarray) -> list[int]:
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def pool_baseline() -> dict:
    pool = pd.read_parquet(EMBED / "pool.parquet")
    q = pd.read_parquet(EMBED / "quirks.parquet")
    ok = np.isfinite(np.load(EMBED / "embedding.npy", mmap_mode="r")[:, 0])
    stripe = q[[f"stripe_{b}" for b in ("green", "red", "nir08")]].max(axis=1).to_numpy()
    qk = quirky(q.fill.to_numpy(), q.cloud.to_numpy(), stripe, pool.night.to_numpy())[ok]
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, ok.sum(), 200_000), rng.integers(0, ok.sum(), 200_000)
    lat, lon = pool.lat.to_numpy()[ok], pool.lon.to_numpy()[ok]
    d = pd.to_datetime(pool.date.astype(str)).to_numpy()[ok]
    return {"n": int(ok.sum()), "quirky": float(qk.mean()), "night": float(pool.night.to_numpy()[ok].mean()),
            "cloud_gt_half": float((q.cloud.to_numpy()[ok] > 0.5).mean()), "fill_gt_half": float((q.fill.to_numpy()[ok] > 0.5).mean()),
            "stripe_gt_005": float((stripe[ok] > 0.05).mean()),
            "km_random_median": float(np.median(hav(lat[i], lon[i], lat[j], lon[j]))),
            "km_random_within100": float((hav(lat[i], lon[i], lat[j], lon[j]) <= 100).mean()),
            "days_random_median": float(np.median(np.abs((d[i] - d[j]).astype("timedelta64[D]").astype(float))))}


def one(name: str, base: dict, prefix: str = "e19", seed: int = 0) -> tuple[dict, dict, list[dict]]:
    od = RUNS / f"{prefix}_{name}_s{seed}"
    s = pd.read_parquet(od / "steps.parquet").sort_values("step").reset_index(drop=True)
    o = pd.read_parquet(od / "offers.parquet")
    meta = json.loads((od / "meta.json").read_text())
    a_min = meta["alpha_min_deg"]
    at_min = np.isclose(s.alpha_deg.to_numpy(), a_min, rtol=1e-4)
    late = s.step.to_numpy() >= FROM
    dates = pd.to_datetime(s.date)
    prev_date = pd.concat([pd.Series([pd.Timestamp(meta["start_date"])]), dates.iloc[:-1]], ignore_index=True)
    gap = (dates - prev_date).abs().dt.days.to_numpy()
    km = s.km_step.to_numpy()
    sl = s[late]
    q75 = np.quantile(sl.alpha_deg, 0.75)
    top = late & (s.alpha_deg.to_numpy() >= q75) & ~at_min
    walk_q = quirky(s.chosen_q_fill, s.chosen_q_cloud, s.chosen_q_stripe, s.night)
    rl = runs_of(at_min[late])
    boxes = set(zip(np.floor(s.lat / 30).astype(int), np.floor(s.lon / 30).astype(int)))
    cl_half = s.chosen_q_cloud.fillna(0).to_numpy() > 0.5
    w = {"walk": name, "seed": seed, "steps": len(s), "unique_tiles": int(s.row.nunique()), "unique_cells": int(s.cell.nunique()),
         "revisit_share": float(1 - s.new_tile.mean()),
         "km_step_median": float(np.median(km[late])), "km_step_median_at_min": float(np.median(km[late & at_min])),
         "within100": float((km[late] <= 100).mean()), "within100_at_min": float((km[late & at_min] <= 100).mean()),
         "km_offered_median": float(o[o.step >= FROM].km.median()), "km_random_median": base["km_random_median"],
         "boxes_30deg": len(boxes), "at_min_share": float(at_min[late].mean()), "in_runs5_share": float(sum(r for r in rl if r >= PLACE) / late.sum()),
         "runs_at_min": len(rl), "runs5": sum(r >= PLACE for r in rl), "run_median": float(np.median(rl)) if rl else 0.0,
         "run_mean": float(np.mean(rl)) if rl else 0.0, "run_max": max(rl) if rl else 0, "alpha_median": float(sl.alpha_deg.median()),
         "alpha_q75": float(q75), "top_steps": int(top.sum()), "shell_short": float((sl.n_shell < 8).mean()),
         "shell_median": float(sl.n_shell.median()), "angle_step_median": float(sl.angle_step_deg.median()),
         "date_gap_median_days": float(np.median(gap[late])), "date_gap_random_days": base["days_random_median"],
         "first_date": str(dates.min().date()), "last_date": str(dates.max().date()),
         "night_share": float(s.night.mean()), "night_pool": base["night"], "night_ratio": float(s.night.mean() / base["night"]),
         "quirky_share": float(walk_q.mean()), "quirky_share_late": float(walk_q[late].mean()), "quirky_pool": base["quirky"],
         "quirky_ratio": float(walk_q.mean() / base["quirky"]),
         "cloud_gt_half_share": float(cl_half[late].mean()), "n_cloud_gt_half": int(cl_half[late].sum()),
         "cloud_gt_half_above_min": float((~at_min[late & cl_half]).mean()) if (late & cl_half).any() else float("nan"),
         "share_glance": float(sl.share_glance.mean()), "share_grid": float(sl.share_grid.mean()), "share_prog": float(sl.share_prog.mean()),
         "share_glance_at_min": float(s.share_glance[late & at_min].mean()), "share_glance_top": float(s.share_glance[top].mean()),
         "share_grid_at_min": float(s.share_grid[late & at_min].mean()), "share_grid_top": float(s.share_grid[top].mean()),
         "share_prog_at_min": float(s.share_prog[late & at_min].mean()), "share_prog_top": float(s.share_prog[top].mean()),
         "best_offer": float(sl.best_offer.mean()), "km_from_start_max": float(s.km_from_start.max()),
         "alpha_min_deg": a_min, "alpha_max_deg": meta["alpha_max_deg"], "git": meta.get("git", "")}
    ol = o[o.step >= FROM].copy()
    ol["night"] = ol.night.astype(float)
    off = ol.groupby("step")[["q_cloud", "q_fill", "q_stripe", "night"]].mean()
    ch = ol[ol.chosen].set_index("step")[["q_cloud", "q_fill", "q_stripe", "night"]]
    d = (ch - off.loc[ch.index])
    t = {"walk": name, "seed": seed, **{f"{c}_chosen": float(ch[c].mean()) for c in ch}, **{f"{c}_offered": float(off[c].mean()) for c in off},
         **{f"{c}_diff": float(d[c].mean()) for c in d}}
    for c in ("q_cloud", "q_fill", "q_stripe", "night"):
        t[f"{c}_diff_h1"] = float(d.loc[d.index[: len(d) // 2], c].mean())
        t[f"{c}_diff_h2"] = float(d.loc[d.index[len(d) // 2 :], c].mean())
    r = [{"walk": name, "seed": seed, "run": i, "length": n} for i, n in enumerate(rl)]
    return w, t, r


def main() -> None:
    import sys

    prefix = sys.argv[1] if len(sys.argv) > 1 else "e19"  # smoke_e19 to test on the smoke walks (nothing is written then)
    OUT.mkdir(parents=True, exist_ok=True)
    base = pool_baseline()
    print("pool:", json.dumps(base, indent=1))
    W, T, R = [], [], []
    for seed in range(4):
        for name in WALKS:
            if not (RUNS / f"{prefix}_{name}_s{seed}" / "steps.parquet").exists():
                continue
            w, t, r = one(name, base, prefix, seed)
            W.append(w), T.append(t), R.extend(r)
    lab = lambda d: d.assign(walk=d.walk + "_s" + d.seed.astype(str)).set_index("walk").drop(columns="seed").T  # noqa: E731
    walks, taste = lab(pd.DataFrame(W)), lab(pd.DataFrame(T))
    if prefix != "e19":
        with pd.option_context("display.max_rows", 200, "display.width", 200):
            print(walks, taste)
        return
    pd.DataFrame(W).to_csv(OUT / "walks.csv", index=False)
    pd.DataFrame(T).to_csv(OUT / "taste.csv", index=False)
    pd.DataFrame(R).to_csv(OUT / "runs.csv", index=False)
    (OUT / "pool.json").write_text(json.dumps(base, indent=1))
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(walks)
        print(taste)


if __name__ == "__main__":
    main()
