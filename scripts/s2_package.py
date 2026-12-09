"""Nine-band path packages (notes/brief_nineband_build.md, D2.3): native 10 m crops from a walk, for the fine-tunes.

    python scripts/s2_package.py curious runs/nineband/geo_curious/w000 --px 128 --out <dir>
    python scripts/s2_package.py null runs/nineband/geo_null/w000 --n <the curious package's N> --px 128 --out <dir>

- Curious: for each step, the top-k grid cells of the chosen tile (steps.parquet topk_cells, k = 4); in each cell (native bounds
  round(k * 1068 / 4), ~267 px) the centred 256 px square: one crop at --px 256, its 2 x 2 quarters at --px 128. Each crop's weight is
  exp(I / tau) with I its cell's novelty at the choice (crops.parquet n), tau solved by bisection so that the weights' ESS is 0.5 N
  (the G1 rule, gen/g1_gan.ess), normalised to mean 1. The GAN draws by weight (a weighted sampler, as G1: weights.npy).
- Null: every cell of every step's tile (16 cells, the same cut), uniform, subsampled without replacement (seeded) to N.
- Native crops are fetched again from the archive (Moe 2026-12-09; data/s2l1c_store.S2L1CStore.native): the same normalised array the
  eyes saw, at 10 m, uint8.
Writes <out>/: crops.npy (uint8 [N, 9, px, px], memory-mappable), weights.npy (float64 [N], mean 1; ones for the Null), crops.parquet
(one row per crop: walk, step, tile, cell, sub, y, x, novelty, weight), package.json (N, tau, ESS, the walk, git, sizes), and two
contact sheets, 432 and 843 (brief: each package ships with a contact sheet in 4-3-2 and 8-4-3).
Set by hand here: the centred 256 px square in a cell, the 2 x 2 quarters at 128 px, the ESS target, crop novelty as I (raw, as logged).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.s2l1c_store import GRID, NATIVE_PX, S2L1CStore, cache_root, crop_bounds, render  # noqa: E402

ESS_TARGET = 0.5


def ess(w: np.ndarray) -> float:
    w = np.asarray(w, np.float64)
    return float(w.sum() ** 2 / (w**2).sum())


def weights(I: np.ndarray, tau: float) -> np.ndarray:
    a = np.asarray(I, np.float64) / tau
    w = np.exp(a - a.max())
    return w / w.mean()


def solve_tau(I: np.ndarray) -> dict:
    """tau such that ESS(exp(I / tau)) = ESS_TARGET * N (bisection in log tau, as gen/g1_gan.solve_tau). Each crop appears once, so the
    limit as tau -> infinity is N."""
    n = len(I)
    target = ESS_TARGET * n
    lo, hi = math.log(1e-6), math.log(1e4)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if ess(weights(I, math.exp(mid))) < target:
            lo = mid
        else:
            hi = mid
    tau = math.exp(hi)
    w = np.sort(weights(I, tau))[::-1]
    return {"N": n, "ess_target_share": ESS_TARGET, "tau": tau, "ess": ess(w), "ess_share": ess(w) / n, "max_over_median": float(w[0] / np.median(w)),
            "top1_share": float(w[: max(1, n // 100)].sum() / w.sum()), "top10_share": float(w[: max(1, n // 10)].sum() / w.sum())}


def cuts(px: int) -> list[tuple[int, int, int]]:
    """(sub, dy, dx) inside a cell's centred 256 px square."""
    if px == 256:
        return [(0, 0, 0)]
    assert px == 128, px
    return [(0, 0, 0), (1, 0, 128), (2, 128, 0), (3, 128, 128)]


def crop_table(walk: Path, cond: str, px: int) -> pd.DataFrame:
    s = pd.read_parquet(walk / "steps.parquet", columns=["step", "tile_idx", "topk_cells"])
    cb = crop_bounds()
    rows = []
    if cond == "curious":
        cr = pd.read_parquet(walk / "crops.parquet", columns=["step", "tile_idx", "crop", "n", "chosen"])
        cr = cr[cr.chosen].set_index(["step", "crop"]).n
        for r in s.itertuples():
            for c in map(int, r.topk_cells.split(",")):
                rows.append((r.step, r.tile_idx, c, float(cr.loc[(r.step, c)])))
    else:
        rows = [(r.step, r.tile_idx, c, np.nan) for r in s.itertuples() for c in range(GRID * GRID)]
    t = pd.DataFrame(rows, columns=["step", "tile_idx", "cell", "novelty"])
    sub = pd.DataFrame(cuts(px), columns=["sub", "dy", "dx"])
    t = t.merge(sub, how="cross")
    m = (cb[1:] + cb[:-1]) // 2  # cell centres
    t["y"] = m[t.cell.to_numpy() // GRID] - 128 + t.dy
    t["x"] = m[t.cell.to_numpy() % GRID] - 128 + t.dx
    assert t.y.min() >= 0 and (t.y + px).max() <= NATIVE_PX
    return t.drop(columns=["dy", "dx"])


def contact(crops: np.ndarray, sel: np.ndarray, labels: list[str], composite: str, title: str, path: Path, th: int = 96, cols: int = 20) -> None:
    from PIL import Image, ImageDraw

    rows = int(np.ceil(len(sel) / cols))
    im = Image.new("RGB", (cols * th, 26 + rows * (th + 12)), (250, 250, 248))
    dr = ImageDraw.Draw(im)
    dr.text((4, 4), f"{title}  Composite {composite} (DW-normalised, as stored).", fill=(43, 43, 42))
    for k, (i, lab) in enumerate(zip(sel, labels)):
        x0, y0 = (k % cols) * th, 26 + (k // cols) * (th + 12)
        im.paste(Image.fromarray(render(crops[i], composite, channels_last=False)).resize((th, th), Image.Resampling.BILINEAR), (x0, y0))
        dr.text((x0 + 2, y0 + th), lab, fill=(43, 43, 42))
    im.save(path, quality=88)


def build(cond: str, walk: Path, out: Path, px: int, n: int | None, seed: int, workers: int, cache: str | None) -> Path:
    t0 = time.time()
    t = crop_table(walk, cond, px)
    info = {"condition": cond, "walk": str(walk), "px": px, "available": len(t), "seed": seed}
    if cond == "curious":
        if n is not None and n < len(t):
            raise SystemExit("the curious package takes every attended crop; --n is for the Null")
        sol = solve_tau(t.novelty.to_numpy())
        t["weight"] = weights(t.novelty.to_numpy(), sol["tau"])
        info["weights"] = sol
    else:
        assert n is not None and n <= len(t), f"--n (the curious package's N) is needed and must be <= {len(t)}"
        t = t.iloc[np.sort(np.random.default_rng(seed).choice(len(t), n, replace=False))].reset_index(drop=True)
        t["weight"] = 1.0
    N = len(t)
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.uint8, shape=(N, 9, px, px))
    store = S2L1CStore(cache_dir=cache_root({"cache_dir": cache}), workers=workers)
    by_tile = {k: g.index.to_numpy() for k, g in t.groupby("tile_idx")}
    failed = []
    from tqdm import tqdm

    for tile, a in tqdm(store.native_many(list(by_tile)), total=len(by_tile), desc=f"native {cond}", mininterval=10):
        if a is None:
            failed.append(int(tile))
            continue
        for i in by_tile[tile]:
            y, x = int(t.y[i]), int(t.x[i])
            arr[i] = a[:, y : y + px, x : x + px]
    arr.flush()
    if failed:
        raise RuntimeError(f"{len(failed)} tiles could not be fetched: {failed[:10]}")
    np.save(out / "weights.npy", t.weight.to_numpy(np.float64))
    t.insert(0, "walk", walk.name)
    t.to_parquet(out / "crops.parquet")
    rng = np.random.default_rng(seed + 1)
    sel = np.sort(rng.choice(N, min(N, 200), replace=False))
    top = np.argsort(-t.weight.to_numpy())[:40] if cond == "curious" else np.array([], int)
    sel = np.r_[top, sel]
    labels = [f"w{t.weight[i]:.1f} s{t.step[i]}" for i in sel]
    for comp in ("432", "843"):
        contact(arr, sel, labels, comp, f"{cond} package from {walk}: {N} crops of {px} px"
                + (" (first 40: the heaviest; then 200 at random)" if cond == "curious" else " (200 at random)"), out / f"contact_{comp}.jpg")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    info.update(N=N, unique_tiles=len(by_tile), seconds=round(time.time() - t0, 1), git=git, store=store.summary(),
                bytes=int(arr.nbytes), time=time.strftime("%Y-%m-%d %H:%M"))
    (out / "package.json").write_text(json.dumps(info, indent=2, default=str))
    store.close()
    print(json.dumps({k: v for k, v in info.items() if k != "store"}, indent=2, default=str))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("condition", choices=("curious", "null"))
    ap.add_argument("walk", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--px", type=int, default=128, choices=(128, 256))
    ap.add_argument("--n", type=int, help="Null: the curious package's N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache")
    a = ap.parse_args()
    build(a.condition, a.walk, a.out, a.px, a.n, a.seed, a.workers, a.cache)


if __name__ == "__main__":
    main()
