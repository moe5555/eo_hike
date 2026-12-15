"""Experiment 18 readout (notes/brief_direction_rule.md; predictions 216-220): radius by direction, reinforce / diminish / zero.

    .venv/bin/python analysis/e18_direction/readout.py     # -> notes/18_direction/results/walks.csv, slots.csv

Definitions (the brief's readouts; steps 51-999, the first steps with the ladder):
- near = the offer taken had slot radius <= 30 km (cut at 30.5: the ladder's 30.2 km), as e14;
- repeat = a counted move into the same slot as the previous counted move (both counted, consecutive steps);
- straightness = net displacement / path length over each window of 20 moves (median over windows);
- return = a move onto a cell visited earlier in the walk (from step 0);
- place = a maximal run of near moves, at least 5 long; reach = max km from the start; unique cells over the whole walk;
- track alignment = among moves of 30-990 km, the share whose initial bearing lies within 22.5 deg of the local descending-track
  axis, either way (chance 0.25). The axis at a point: the nearest day path/row centre (median over the archive's day scenes, rows
  1-125), and the bearing between its path's neighbouring rows' centres (row - 1 to row + 1, or the one neighbour there is).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "landsat1"
OUT = ROOT / "notes" / "18_direction" / "results"
FROM, NEAR, PLACE, WIN = 51, 30.5, 5, 20
GAINS = ("reinforce", "diminish", "zero")
R_KM = 6371.0088


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(la1, lo1, la2, lo2):
    la1, la2, dl = np.radians(la1), np.radians(la2), np.radians(np.asarray(lo2) - np.asarray(lo1))
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(la2), np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dl))) % 360.0


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    out, a = [], None
    for i, m in enumerate(mask):
        if m and a is None:
            a = i
        elif not m and a is not None:
            out.append((a, i))
            a = None
    if a is not None:
        out.append((a, len(mask)))
    return out


def track_axes() -> tuple[cKDTree, np.ndarray]:
    """A KD tree over the day path/row centres (unit vectors) and the track axis bearing at each."""
    s = pd.read_parquet(ROOT / "data" / "landsat1" / "scenes.parquet", columns=["path", "wrs_row", "night", "centre_lat", "centre_lon"])
    s = s[(~s.night.astype(bool)) & s.wrs_row.between(1, 125)]
    c = s.groupby(["path", "wrs_row"])[["centre_lat", "centre_lon"]].median()
    ax = np.full(len(c), np.nan)
    keys = {k: i for i, k in enumerate(c.index)}
    la, lo = c.centre_lat.to_numpy(), c.centre_lon.to_numpy()
    for (p, r), i in keys.items():
        a, b = keys.get((p, r - 1), i), keys.get((p, r + 1), i)
        if a != b:
            ax[i] = bearing(la[a], lo[a], la[b], lo[b])
    ok = np.isfinite(ax)
    la, lo, ax = la[ok], lo[ok], ax[ok]
    xyz = np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], 1)
    return cKDTree(xyz), ax


def walk(d: Path, tree: cKDTree, axes: np.ndarray) -> tuple[dict, pd.DataFrame]:
    s = pd.read_parquet(d / "steps.parquet").sort_values("step").reset_index(drop=True)
    w = s[s.step >= FROM].reset_index(drop=True)
    r = w.r_km.to_numpy(float)
    near = r <= NEAR
    places = [(a, b) for a, b in runs_of(near) if b - a >= PLACE]
    # repeat: consecutive counted moves into the same slot
    slot, cnt = s.dir_slot.to_numpy(int), s.dir_counted.to_numpy(bool)
    i = np.where(s.step.to_numpy() >= FROM)[0]
    i = i[i >= 1]
    both = cnt[i] & cnt[i - 1]
    repeat = float(np.mean(slot[i][both] == slot[i - 1][both])) if both.any() else np.nan
    # straightness over windows of WIN moves
    la, lo, dist = s.lat.to_numpy(), s.lon.to_numpy(), s.dist_km.to_numpy(float)
    st = []
    for a in range(FROM, len(s) - WIN):
        path = dist[a + 1 : a + WIN + 1].sum()
        if path > 0:
            st.append(hav(la[a], lo[a], la[a + WIN], lo[a + WIN]) / path)
    # returns
    seen, ret = set(), []
    for k, c in enumerate(s.tile_idx.to_numpy()):
        if k >= FROM:
            ret.append(c in seen)
        seen.add(c)
    # track alignment: moves of 30-990 km, bearing at the departure point against the local axis
    mv = (s.step.to_numpy() >= FROM) & (dist >= 30) & (dist <= 990)
    k = np.where(mv)[0]
    k = k[k >= 1]
    b = bearing(la[k - 1], lo[k - 1], la[k], lo[k])
    xyz = np.stack([np.cos(np.radians(la[k - 1])) * np.cos(np.radians(lo[k - 1])), np.cos(np.radians(la[k - 1])) * np.sin(np.radians(lo[k - 1])), np.sin(np.radians(la[k - 1]))], 1)
    ax = axes[tree.query(xyz)[1]]
    diff = np.abs((b - ax + 90.0) % 180.0 - 90.0)  # angle between two undirected lines, 0-90
    reach = hav(la[0], lo[0], la, lo)
    row = {"steps": len(w), "last_date": str(s.acq_date.iloc[-1])[:10], "near": float(np.mean(near)), "repeat": repeat,
           "straight": float(np.median(st)), "returns": float(np.mean(ret)), "places": len(places),
           "place_median": float(np.median([b - a for a, b in places])) if places else 0.0, "reach_km": float(reach.max()),
           "unique_cells": int(s.grid_cell.nunique()), "track_moves": int(len(k)), "track_aligned": float(np.mean(diff <= 22.5)) if len(k) else np.nan,
           "uncounted": int((~cnt[s.step.to_numpy() >= FROM]).sum())}
    sl = w[w.dir_slot >= 0].dir_slot.value_counts(normalize=True).reindex(range(8), fill_value=0.0)
    row["top_slot"] = int(sl.idxmax())
    return row, sl


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tree, axes = track_axes()
    rows, slots = [], []
    for walker, cfg in (("curious", "two_top4"), ("null", "null")):
        for g in GAINS:
            for seed in range(4):
                d = RUNS / f"e18_l1_{cfg}_{g}_s{seed}"
                if not (d / "final.pt").exists():
                    continue
                row, sl = walk(d, tree, axes)
                rows.append({"gain": g, "walker": walker, "seed": seed, **row})
                slots.append({"gain": g, "walker": walker, "seed": seed, **{f"slot{k}": float(v) for k, v in sl.items()}})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "walks.csv", index=False)
    pd.DataFrame(slots).to_csv(OUT / "slots.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
