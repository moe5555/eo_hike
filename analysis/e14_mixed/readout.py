"""Experiments 14 (mixed-distance offers) and 15 (absolute yardstick) against the current design (e12_l1): predictions 186-194.

    .venv/bin/python analysis/e14_mixed/readout.py          # every finished walk of the three designs -> notes/14_mixed/results/

Walks: runs/landsat1/{e12_l1_two_top4, e12_l1_null, e14_l1_two_top4_mixed, e14_l1_null_mixed, e15_l1_two_top4_abs, e15_l1_null_abs}_s{0..3}.
Definitions (notes/06_characters/expectations.md, experiments 14 and 15, fixed before any walk):
- steps from 50; r = the radius of the offer taken (r_km: the radius rule's radius, or in e14 the slot radius of the offer taken);
- near = r <= 30 km (cut at 30.5 so that the mixed slot of 30.2 km counts, as 186 intends), far = r >= 490 km, at r_min = r <= 15 km, at r_max = r >= 2,000 km;
- place = a maximal run of steps with r <= 30 km, at least 5 steps long;
- 188: per step, near-minus-far novelty = mean z (within the step's offers) of grid and glance novelty over the near offers (slot <= 30 km)
  minus over the far offers (slot >= 490 km); compared for the 5 steps before a place ends with a far step against the whole place;
- 189: chosen minus offered tile cloud (mean of the 16 crops' QA cloud, crops.parquet) and selz of brightness (the cached image table of
  analysis/e12/readouts.py, extended to new tiles from the store);
- 191: mean drive d from step 100.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "landsat1"
OUT = ROOT / "notes" / "14_mixed" / "results"
DESIGNS = {"current": ("e12_l1_two_top4", "e12_l1_null"), "mixed": ("e14_l1_two_top4_mixed", "e14_l1_null_mixed"),
           "absolute": ("e15_l1_two_top4_abs", "e15_l1_null_abs")}
FROM, NEAR, FAR, RMIN, RMAX, PLACE = 50, 30.5, 489.9, 15.01, 1999.0, 5  # NEAR 30.5: the mixed second slot is 30.2 km ("30 km" in 186)
EARTH = 6371.0088


def hav(la1, lo1, la2, lo2):
    p1, p2, dl = np.radians(la1), np.radians(la2), np.radians(np.asarray(lo2) - lo1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH * np.arcsin(np.sqrt(a))


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True: (start, end exclusive)."""
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def selz(c: pd.DataFrame, col: str) -> float:
    g = c.groupby("step")[col]
    mu, sd = g.transform("mean"), g.transform("std", ddof=0)
    z = ((c[col] - mu) / sd)[c.chosen & (sd > 1e-12)]
    return float(z.mean()) if len(z) else np.nan


def zwithin(c: pd.DataFrame, col: str) -> pd.Series:
    g = c.groupby("step")[col]
    sd = g.transform("std", ddof=0)
    return ((c[col] - g.transform("mean")) / sd.where(sd > 1e-12)).fillna(0.0)


def brightness(keys) -> pd.Series:
    sys.path[:0] = [str(ROOT / "analysis" / "e12"), str(ROOT)]
    import readouts as E12  # noqa: E402  (analysis/e12/readouts.py: the cached image table, extended from the store)

    return E12.image_tables(keys).brightness


def walk(design: str, cond: str, seed: int, d: Path) -> tuple[dict, dict]:
    s = pd.read_parquet(d / "steps.parquet").sort_values("step").reset_index(drop=True)
    c = pd.read_parquet(d / "candidates.parquet")
    s50 = s[s.step >= FROM].reset_index(drop=True)
    r = s50.r_km.to_numpy(float)
    near = r <= NEAR
    places = [(a, b) for a, b in runs_of(near) if b - a >= PLACE]
    reach = hav(s.lat.iloc[0], s.lon.iloc[0], s.lat.to_numpy(), s.lon.to_numpy())
    row = {"design": design, "walker": "null" if "null" in cond else "curious", "seed": seed, "steps": len(s50),
           "near": float(np.mean(near)), "far": float(np.mean(r >= FAR)), "at_rmin": float(np.mean(r <= RMIN)), "at_rmax": float(np.mean(r >= RMAX)),
           "r_nan": float(np.mean(~np.isfinite(r))), "places": len(places), "place_median": float(np.median([b - a for a, b in places])) if places else 0.0,
           "steps_in_places": float(sum(b - a for a, b in places) / len(s50)), "reach_km": float(reach.max()), "unique_cells": int(s.grid_cell.nunique()),
           "drive_d_mean": float(s[s.step >= 100].drive_d.mean())}
    # post hoc (after the walks): places expected if near steps were independent at the walk's own near share (200 shuffles of the near sequence)
    rng = np.random.default_rng(seed)
    row["places_shuffled"] = float(np.mean([sum(1 for a, b in runs_of(rng.permutation(near)) if b - a >= PLACE) for _ in range(200)]))
    row["p_near_after_near"] = float(np.mean(near[1:][near[:-1]])) if near[:-1].any() else np.nan
    # post hoc: does how interesting the current tile is (the logged drive signal x, which steers nothing in e14) predict the next step's distance?
    row["rho_drive_next_logr"] = float(pd.Series(s50.drive_x.to_numpy()[:-1]).corr(pd.Series(np.log(r[1:])), method="spearman"))
    # 189: cloud (crops) and brightness (image table) at the choice
    c50 = c[c.step >= FROM].copy()
    cr = pd.read_parquet(d / "crops.parquet", columns=["step", "tile_idx", "cloud"])
    cl = cr[cr.step >= FROM].groupby(["step", "tile_idx"]).cloud.mean().rename("tile_cloud")
    c50 = c50.join(cl, on=["step", "tile_idx"])
    off = c50.groupby("step").tile_cloud.mean()
    ch = c50[c50.chosen].set_index("step").tile_cloud
    row["cloud_chosen_minus_offered"] = float((ch - off.reindex(ch.index)).mean())
    c50["brightness"] = brightness(c50.tile_idx.astype(int).unique()).reindex(c50.tile_idx.astype(int)).to_numpy()
    row["brightness_coverage"] = float(c50.brightness.notna().mean())
    row["selz_brightness"] = selz(c50, "brightness")
    # 188 (mixed only): near-minus-far novelty before leaving a place by a far step, against the whole place
    ext = {}
    if "slot_km" in c50:
        c50["nz"] = 0.5 * (zwithin(c50, "n") + zwithin(c50, "n_glance"))
        g = c50.groupby("step")
        nf = (c50[c50.slot_km <= NEAR].groupby("step").nz.mean() - c50[c50.slot_km >= FAR].groupby("step").nz.mean()).rename("near_minus_far")
        stp = s50.step.to_numpy()
        pre, whole = [], []
        for a, b in places:
            if b < len(r) and r[b] >= FAR:  # the place ends with a far step
                pre += nf.reindex(stp[max(a, b - 5):b]).dropna().tolist()
                whole += nf.reindex(stp[a:b]).dropna().tolist()
        row.update(far_exits=int(sum(1 for a, b in places if b < len(r) and r[b] >= FAR)),
                   nmf_before_exit=float(np.mean(pre)) if pre else np.nan, nmf_place=float(np.mean(whole)) if whole else np.nan)
        ext = {"slot_taken": s50.r_km.round(0).value_counts(normalize=True).sort_index().to_dict(),
               # post hoc: how novel each distance's offer is (z within the step), and how often an offer at that distance is taken
               "slot_novelty": c50.assign(slot=c50.slot_km.round(0)).groupby("slot").agg(novelty_z=("nz", "mean"), taken=("chosen", "mean"))}
    return row, ext


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, slots, nov = [], [], []
    for design, conds in DESIGNS.items():
        for cond in conds:
            for seed in range(4):
                d = RUNS / f"{cond}_s{seed}"
                if not (d / "final.pt").exists():
                    continue
                row, ext = walk(design, cond, seed, d)
                rows.append(row)
                if ext:
                    slots.append({"walker": row["walker"], "seed": seed, **{f"{int(k)} km": v for k, v in ext["slot_taken"].items()}})
                    nov.append(ext["slot_novelty"].reset_index().assign(walker=row["walker"], seed=seed))
                print(f"[e14] {design:8s} {row['walker']:7s} s{seed}: near {row['near']:.2f} far {row['far']:.2f} at r_min {row['at_rmin']:.2f} "
                      f"places {row['places']} (median {row['place_median']:.0f}) reach {row['reach_km']:.0f} km", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "walks.csv", index=False, float_format="%.4f")
    if slots:
        pd.DataFrame(slots).to_csv(OUT / "mixed_slots.csv", index=False, float_format="%.4f")
        pd.concat(nov).to_csv(OUT / "mixed_slot_novelty.csv", index=False, float_format="%.4f")
    # 194: curious minus Null per seed pair, per design
    P = R.pivot_table(index=["design", "seed"], columns="walker", values=["at_rmin", "places", "near", "reach_km"])
    gaps = pd.DataFrame({k: P[(k, "curious")] - P[(k, "null")] for k in ("at_rmin", "places", "near", "reach_km")}).dropna(how="all")
    gaps.to_csv(OUT / "gaps.csv", float_format="%.4f")
    print(gaps.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
