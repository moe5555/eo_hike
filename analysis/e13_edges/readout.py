"""Experiment 13: does the curious walker follow the edges of the archive? Offline readout on existing walks; nothing here touches a walker.

    .venv/bin/python analysis/e13_edges/readout.py e12       # the e12 mission factorial (runs/landsat1/e12_l1_*_s{0,1}): predictions 179-184
    .venv/bin/python analysis/e13_edges/readout.py dryrun    # the dry runs (runs/landsat1/dryrun/): where the hypothesis came from, not a test
    .venv/bin/python analysis/e13_edges/readout.py gen1      # generation 1 (runs/landsat1/gen1/, on the PC): prediction 185

Definitions (fixed in notes/06_characters/expectations.md, experiment 13, before this readout ran):
- edge tile: fill (no-data pixels of the archive as stored) above 1 % of the tile. Tile fill is the store's quirk column: the cached image
  table of e12 (data/sheet/e12_l1_images.parquet, analysis/e12/readouts.py) or q_fill in the clock walker's candidates.parquet.
- edge run: a maximal run of consecutive chosen edge tiles. Steps from 50.
- 182: a conditional logit over each step's offers with fill and brightness, both z-scored within the step; 95 % interval by bootstrap over
  blocks of 50 steps (pooled walks of one kind). Brightness is the mean pixel of the one view (e12 only; the clock walks log no brightness).
- 183: on chosen tiles with fill above 1 % and at least 4 crops below 5 % fill: is the top crop (rank 0, the crop the grid eye found most
  novel) a crop below 5 % fill that touches (4-neighbour) a crop above 50 % fill, against the share of such crops among the tile's crops
  below 5 % fill (chance).
- 184: the side of the fill: the fill-weighted mean position of the 16 crops relative to the tile centre; east/west if |dx| > |dy|
  (the swath edge), else north/south (a scene boundary inside a pass, cut by the one-product-per-date rule). Crop 0 is the north-west corner.
Outputs: notes/13_edges/results/<set>_{walks,logit,crops,sides}.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "landsat1"
OUT = ROOT / "notes" / "13_edges" / "results"
EDGE, LOW, HIGH, FROM, BLOCK, BOOT = 0.01, 0.05, 0.5, 50, 50, 400


def walks(kind: str) -> list[tuple[str, str, Path]]:
    """(condition, walk, dir) for one set."""
    if kind == "e12":
        ds = sorted(d for d in RUNS.glob("e12_l1_*_s[01]") if "smoke" not in d.name and (d / "final.pt").exists())
        return [(d.name.rsplit("_s", 1)[0].replace("e12_l1_", ""), "s" + d.name.rsplit("_s", 1)[1], d) for d in ds]
    base = RUNS / kind
    return [(c.name, w.name, w) for c in sorted(base.iterdir()) if c.is_dir() and c.name != "logs" for w in sorted(c.glob("w[0-9][0-9][0-9]"))
            if (w / "candidates.parquet").exists()]


def offers(kind: str, d: Path) -> pd.DataFrame:
    """Every offer from step FROM: step, tile_idx, chosen, fill, brightness (NaN where not logged)."""
    c = pd.read_parquet(d / "candidates.parquet")
    c = c[c.step >= FROM].copy()
    if kind == "e12":
        img = pd.read_parquet(ROOT / "data" / "sheet" / "e12_l1_images.parquet").drop_duplicates("tile_idx").set_index("tile_idx")
        k = c.tile_idx.astype(int)
        assert k.isin(img.index).all(), f"{d.name}: offers missing from the image table"
        c["fill"], c["brightness"] = img.fill.reindex(k).to_numpy(), img.brightness.reindex(k).to_numpy()
    else:
        c["fill"], c["brightness"] = c.q_fill.to_numpy(), np.nan
    return c[["step", "tile_idx", "chosen", "fill", "brightness"]]


def runs_of(x: np.ndarray) -> np.ndarray:
    r, cur = [], 0
    for v in x:
        if v:
            cur += 1
        elif cur:
            r.append(cur)
            cur = 0
    if cur:
        r.append(cur)
    return np.array(r, dtype=int)


def walk_row(c: pd.DataFrame) -> dict:
    ch = c[c.chosen].sort_values("step")
    e = (ch.fill > EDGE).to_numpy()
    off = c.assign(e=c.fill > EDGE).groupby("step").e.mean().mean()
    r = runs_of(e)
    return {"steps": len(ch), "edge_share": e.mean(), "offered_edge_share": off, "chosen_minus_offered": e.mean() - off,
            "edge_runs": len(r), "runs_ge10": int((r >= 10).sum()), "longest_run": int(r.max()) if len(r) else 0,
            "mean_run": float(r.mean()) if len(r) else 0.0}


def zwithin(c: pd.DataFrame, col: str) -> np.ndarray:
    g = c.groupby("step")[col]
    sd = g.transform("std", ddof=0).to_numpy()
    return np.where(sd > 1e-12, (c[col].to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 1e-12, sd, 1), 0.0)


def logit_data(c: pd.DataFrame, walk: str) -> list[tuple[str, int, np.ndarray, int]]:
    """Per step: (walk, block, X of the offers [fill_z, bright_z], index of the chosen offer)."""
    c = c.reset_index(drop=True)
    X = np.c_[zwithin(c, "fill"), zwithin(c, "brightness")]
    out = []
    for s, ix in c.groupby("step").indices.items():
        ch = np.flatnonzero(c.chosen.to_numpy()[ix])
        if len(ix) > 1 and len(ch) == 1 and np.abs(X[ix]).sum() > 0:
            out.append((walk, int(s) // BLOCK, X[ix], int(ch[0])))
    return out


def stack(data: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offers padded to the largest choice set: X [steps, k, 2], mask [steps, k], chosen index [steps]."""
    k = max(len(x) for _, _, x, _ in data)
    X, M = np.zeros((len(data), k, 2)), np.zeros((len(data), k), bool)
    for i, (_, _, x, _) in enumerate(data):
        X[i, :len(x)], M[i, :len(x)] = x, True
    return X, M, np.array([c for *_, c in data])


def fit(X: np.ndarray, M: np.ndarray, C: np.ndarray) -> np.ndarray:
    xc = X[np.arange(len(C)), C]

    def nll(b):
        u = np.where(M, X @ b, -np.inf)
        lse = logsumexp(u, axis=1)
        p = np.exp(u - lse[:, None])
        return -((xc @ b).sum() - lse.sum()), -(xc.sum(0) - np.einsum("sk,skj->j", p, X))
    return minimize(nll, np.zeros(2), jac=True, method="BFGS").x


def logit(data: list, seed: int = 0) -> dict:
    X, M, C = stack(data)
    b = fit(X, M, C)
    keys = {}
    for i, row in enumerate(data):
        keys.setdefault((row[0], row[1]), []).append(i)
    blocks, rng, bs = list(keys.values()), np.random.default_rng(seed), []
    for _ in range(BOOT):
        ix = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        bs.append(fit(X[ix], M[ix], C[ix]))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return {"steps": len(data), "b_fill": b[0], "b_fill_lo": lo[0], "b_fill_hi": hi[0], "b_bright": b[1], "b_bright_lo": lo[1], "b_bright_hi": hi[1]}


def crop_rows(d: Path, c: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """183 and 184 on the chosen tiles: (adjacency rows, side rows)."""
    f = d / "crops.parquet"
    if not f.exists():
        return [], []
    cr = pd.read_parquet(f, columns=["step", "tile_idx", "crop", "rank", "fill", "chosen"])
    cr = cr[cr.chosen & (cr.step >= FROM)]
    edge_steps = set(c[c.chosen & (c.fill > EDGE)].step)
    adj, sides = [], []
    for s, g in cr[cr.step.isin(edge_steps)].groupby("step"):
        if len(g) != 16:
            continue
        g = g.sort_values("crop")
        fl = g.fill.to_numpy().reshape(4, 4)
        if fl.sum() > 0:
            yy, xx = np.mgrid[0:4, 0:4] - 1.5
            dx, dy = (fl * xx).sum() / fl.sum(), (fl * yy).sum() / fl.sum()
            sides.append({"step": s, "side": "east/west" if abs(dx) > abs(dy) else "north/south", "dx": dx, "dy": dy})
        low, high = fl < LOW, fl > HIGH
        if low.sum() < 4 or not high.any():
            continue
        hp = np.pad(high, 1)
        touch = hp[:-2, 1:-1] | hp[2:, 1:-1] | hp[1:-1, :-2] | hp[1:-1, 2:]
        top = int(g.crop.to_numpy()[np.argmin(g["rank"].to_numpy())])
        ty, tx = divmod(top, 4)
        adj.append({"step": s, "top_low": bool(low[ty, tx]), "top_touch": bool(low[ty, tx] and touch[ty, tx]),
                    "chance": float((low & touch).sum() / low.sum())})
    return adj, sides


def main(kind: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    W, L, A, S = [], {}, [], []
    for cond, w, d in walks(kind):
        c = offers(kind, d)
        W.append({"condition": cond, "walk": w, **walk_row(c)})
        if c.brightness.notna().all():
            L.setdefault("null" if cond == "null" else "curious", []).extend(logit_data(c, f"{cond}_{w}"))
        adj, sides = crop_rows(d, c)
        A += [{"condition": cond, "walk": w, **r} for r in adj]
        S += [{"condition": cond, "walk": w, **r} for r in sides]
        print(f"[e13] {kind} {cond} {w}: edge {W[-1]['edge_share']:.3f} offered {W[-1]['offered_edge_share']:.3f} "
              f"runs>=10 {W[-1]['runs_ge10']} longest {W[-1]['longest_run']}", flush=True)
    W = pd.DataFrame(W)
    W.to_csv(OUT / f"{kind}_walks.csv", index=False, float_format="%.4f")
    if L:
        lg = pd.DataFrame([{"walker": k, **logit(v)} for k, v in sorted(L.items())])
        lg.to_csv(OUT / f"{kind}_logit.csv", index=False, float_format="%.4f")
        print(lg.to_string(index=False, float_format="%.3f"))
    if A:
        A = pd.DataFrame(A)
        A["walker"] = np.where(A.condition == "null", "null", "curious")
        ag = A.groupby("walker").agg(tiles=("step", "size"), top_on_low=("top_low", "mean"), top_touch=("top_touch", "mean"),
                                     chance=("chance", "mean"))
        ag["top_touch_given_low"] = A[A.top_low].groupby("walker").top_touch.mean()
        ag["chance_given_low"] = A[A.top_low].groupby("walker").chance.mean()  # the same tiles: those whose top crop is below 5 % fill
        ag.to_csv(OUT / f"{kind}_crops.csv", float_format="%.4f")
        print(ag.to_string(float_format="%.3f"))
    if S:
        S = pd.DataFrame(S)
        S["walker"] = np.where(S.condition == "null", "null", "curious")
        sd = S.groupby("walker").side.value_counts(normalize=True).unstack().assign(n=S.groupby("walker").size())
        sd.to_csv(OUT / f"{kind}_sides.csv", float_format="%.4f")
        print(sd.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "e12")
