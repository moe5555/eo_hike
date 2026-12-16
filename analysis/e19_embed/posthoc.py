"""Experiment 19, post hoc (after seeing the walks): why both walks keep out of cloud, snow and the 1977 band.

    .venv/bin/python analysis/e19_embed/posthoc.py     # -> notes/19_embed/results/posthoc.json

- the map's two halves: the angle between the centroids of cloudy (cloud > 0.5) and clear (cloud < 0.05) pool tiles, and the cloudy share
  of the shell at alpha_min and alpha_max seen from 300 clear and 300 cloudy pool tiles (seed 2);
- the same shell share seen from every 10th tile of each walk;
- neighbours at alpha_min (shell size) by cloud bin, from 3,000 pool tiles (seed 1): a uniform walk on the shell visits tiles in proportion
  to it, so a smaller shell would explain avoidance (it does not);
- brightness (mean glance value) and the share dated from 1977-04-01 (the uncalibrated green band), walks against 20,000 pool tiles;
- the walks' stretches of 8+ steps above alpha_min, with their largest angle and mean cloud taken;
- (added after seeds 1-3, from their sheets) the 1977 band: tiles dated from 1977-04-01 (the uncalibrated green band, olive and yellow in
  the view), their share, the share taken at alpha_min, and the stays of 10+ consecutive band tiles.
Every seed 0-3 whose walk exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "landsat1"
E = Path("/Volumes/Touro/MASat/embed")
OUT = ROOT / "notes" / "19_embed" / "results"


def main() -> None:
    Z = np.load(E / "embedding.npy")
    ok = np.isfinite(Z[:, 0])
    Z = np.nan_to_num(Z)
    q = pd.read_parquet(E / "quirks.parquet")
    pool = pd.read_parquet(E / "pool.parquet")
    cal = json.loads((E / "calibration.json").read_text())
    a0, a1 = cal["alpha_min_deg"], cal["alpha_max_deg"]
    cl = q.cloud.fillna(0).to_numpy()
    cloudy = cl > 0.5

    def shell(i, alpha):
        a = np.degrees(np.arccos(np.clip(Z @ Z[i], -1, 1)))
        a[~ok] = np.inf
        a[i] = np.inf
        return (a >= alpha * 0.75) & (a <= alpha * 1.25)

    res: dict = {}
    cc, kc = Z[ok & cloudy].mean(0), Z[ok & (cl < 0.05)].mean(0)
    res["centroid_angle_cloudy_clear_deg"] = float(np.degrees(np.arccos(cc @ kc / np.linalg.norm(cc) / np.linalg.norm(kc))))
    rng = np.random.default_rng(2)
    for name, m in (("clear", ok & (cl < 0.05)), ("cloudy", ok & cloudy)):
        idx = rng.choice(np.flatnonzero(m), 300, replace=False)
        for tag, al in (("alpha_min", a0), ("alpha_max", a1)):
            sh = [shell(i, al) for i in idx]
            res[f"from_{name}_{tag}_cloudy_share"] = float(np.nanmean([cloudy[s].mean() if s.any() else np.nan for s in sh]))
    rng = np.random.default_rng(1)
    idx = rng.choice(np.flatnonzero(ok), 3000, replace=False)
    deg = np.array([shell(i, a0).sum() for i in idx])
    bins = pd.cut(cl[idx], [-0.01, 0.05, 0.25, 0.5, 0.75, 1.0])
    res["shell_size_alpha_min_by_cloud"] = {str(k): float(v) for k, v in pd.Series(deg).groupby(bins, observed=True).median().items()}
    G = np.load(E / "glances.npy", mmap_mode="r")
    gok = np.load(E / "glances_ok.npy")
    pidx = np.sort(np.random.default_rng(0).choice(np.flatnonzero(gok), 20000, replace=False))
    res["pool_brightness"] = float(G[pidx].reshape(len(pidx), -1).mean())
    res["pool_share_from_1977_04"] = float((pd.to_datetime(pool.date.astype(str)) >= "1977-04-01").mean())
    for sd, n in [(sd, n) for sd in range(4) for n in ("curious", "null", "argmax")]:
        if not (RUNS / f"e19_{n}_s{sd}" / "steps.parquet").exists():
            continue
        s = pd.read_parquet(RUNS / f"e19_{n}_s{sd}" / "steps.parquet").sort_values("step").reset_index(drop=True)
        n = f"{n}_s{sd}"
        sh = [shell(int(r), a0) for r in s.row.to_numpy()[::10]]
        res[f"{n}_walk_alpha_min_shell_cloudy_share"] = float(np.nanmean([cloudy[x].mean() for x in sh if x.any()]))
        res[f"{n}_brightness"] = float(np.mean([G[int(r)].mean() for r in s.row]))
        res[f"{n}_share_from_1977_04"] = float((pd.to_datetime(s.date) >= "1977-04-01").mean())
        off = ~np.isclose(s.alpha_deg.to_numpy(), a0, rtol=1e-4)
        out, i = [], 0
        while i < len(off):
            if off[i]:
                j = i
                while j < len(off) and off[j]:
                    j += 1
                if j - i >= 8:
                    out.append({"from": int(s.step[i]), "to": int(s.step[j - 1]), "alpha_max": round(float(s.alpha_deg[i:j].max()), 1),
                                "cloud": round(float(s.chosen_q_cloud[i:j].mean()), 3)})
                i = j
            else:
                i += 1
        res[f"{n}_stretches_above_alpha_min"] = out
        res[f"{n}_cloud_at_alpha_min"] = float(s.chosen_q_cloud[~off].mean())
        band = (pd.to_datetime(s.date) >= "1977-04-01").to_numpy()
        stays, i = [], 0
        while i < len(band):
            if band[i]:
                j = i
                while j < len(band) and band[j]:
                    j += 1
                if j - i >= 10:
                    stays.append({"from": int(s.step[i]), "length": j - i})
                i = j
            else:
                i += 1
        res[f"{n}_band_share"] = float(band.mean())
        res[f"{n}_band_at_alpha_min"] = float((~off[band]).mean()) if band.any() else None
        res[f"{n}_band_stays_10"] = stays
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "posthoc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
