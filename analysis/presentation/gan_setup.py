"""The generation-1 GAN setup in one picture (for the class presentation, 2026-11-25). notes/brief_gan_g1.md, drawn as simply as possible.

Two rows: the curious wanderer's path -> its tiles, weighted by interest at encounter -> a GAN; the Null's path -> its tiles, all
equal -> the same GAN. The inputs are real: paths and tiles from the dry runs at one start cell (default w001, the Sahara). The weights
follow the brief (e = exp(I / tau) per encounter, summed per tile, the start tile at the median, mean 1, tau solved for ESS = 0.5 N), here
on the dry run's 3,000 steps, for illustration. The invented tiles are G1 samples made on the PC (analysis/presentation/gan_imgs/, final snapshots at 3,840 kimg).

    python analysis/presentation/gan_setup.py [--walk w001] [--out notes/presentation/gan_setup.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.landsat1_store import Landsat1ClockStore  # noqa: E402

BG, INK, MUTED, FAINT = "#FAF9F6", "#1F1F1F", "#6B6B6B", "#D9D6CF"
CUR, NUL = "#E4572E", "#7A7A7A"
FONT = "Avenir Next"


def weights(s: pd.DataFrame, ess_frac: float = 0.5) -> tuple[pd.Series, float]:
    """Per unique image: the brief's weights (e = exp(I / tau) per encounter, summed; the start at the median e; mean 1; ESS = ess_frac N)."""
    I = s.I.to_numpy(float)
    keys = s.image_key.to_numpy(np.int64)

    def w_of(tau: float) -> pd.Series:
        e = np.exp((I - np.nanmax(I)) / tau)  # shifted for overflow; the normalisation removes the shift
        e[0] = np.nanmedian(e[1:])  # the start tile: never an offer
        w = pd.Series(e).groupby(keys).sum()
        return w / w.mean()

    def ess(w: pd.Series) -> float:
        return float(w.sum() ** 2 / (w**2).sum())

    n = len(np.unique(keys))
    lo, hi = 0.05, 50.0
    for _ in range(80):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ess(w_of(mid)) < ess_frac * n else (lo, mid)
    tau = (lo * hi) ** 0.5
    return w_of(tau), tau


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", default="w001")
    ap.add_argument("--n", type=int, default=9, help="tiles shown per row")
    ap.add_argument("--out", default=str(ROOT / "notes/presentation/gan_setup.png"))
    ap.add_argument("--samples", default=str(ROOT / "analysis/presentation/gan_imgs/{cond}_g1_g2_g3_x2.png"),
                    help="sample strips from the PC (rows G1, G2, G3; 10 tiles of 256 px after a 180 px label column, 8 px gaps)")
    ap.add_argument("--pick", default="0,1,2", help="which G1 samples of each strip to show (the first three: not chosen by eye)")
    a = ap.parse_args()

    sc = pd.read_parquet(ROOT / f"runs/landsat1/dryrun/curious/{a.walk}/steps.parquet")
    sn = pd.read_parquet(ROOT / f"runs/landsat1/dryrun/null/{a.walk}/steps.parquet")
    w, tau = weights(sc)
    rng = np.random.default_rng(7)
    # curious: tiles across the range of weights, in walk order; Null: tiles at random, in walk order
    q = w.rank(pct=True)
    pick_c = []
    for lo, hi, k in ((0.97, 1.0, 3), (0.4, 0.8, 3), (0.0, 0.25, a.n - 6)):
        pool = q[(q >= lo) & (q <= hi)].index.to_numpy()
        pick_c += list(rng.choice(pool, k, replace=False))
    order = {k: i for i, k in enumerate(sc.image_key.drop_duplicates())}
    pick_c = sorted(pick_c, key=order.get)
    rng.shuffle(pick_c)  # a GAN sees its data shuffled
    un = sn.image_key.drop_duplicates().to_numpy()
    pick_n = list(rng.choice(un, a.n, replace=False))

    def g1_samples(cond: str) -> list[np.ndarray]:
        im = np.asarray(Image.open(a.samples.format(cond=cond)).convert("RGB"))
        return [im[0:256, 180 + 264 * i : 180 + 264 * i + 256] for i in map(int, a.pick.split(","))]

    fakes = {CUR: g1_samples("curious"), NUL: g1_samples("null")}

    S = Landsat1ClockStore(workers=8)
    tiles, fail, _ = S.get_many([int(k) for k in pick_c + pick_n], timeout=180)
    assert not fail, fail

    world = pd.read_parquet(ROOT / "data/landsat1/index.parquet", columns=["lat", "lon"]).sample(80000, random_state=0)

    plt.rcParams.update({"font.family": FONT, "text.color": INK, "font.size": 12})
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 16), ax.set_ylim(0, 9), ax.axis("off")
    ax.text(0.5, 8.45, "Generation one: two walks, two GANs", fontsize=26, weight="demibold", va="center")
    ax.text(0.5, 7.95, "Each GAN learns to invent new satellite tiles from the 10,000 tiles that one walk passed through.",
            fontsize=13, color=MUTED, va="center")

    MX0, MW = 0.5, 3.0  # the world map: equirectangular, the whole globe
    MH = MW * 180 / 360

    def to_map(lon, lat, yc):
        return MX0 + (np.asarray(lon) + 180) / 360 * MW, yc - MH / 2 + (np.asarray(lat) + 90) / 180 * MH

    def path(yc, s, col):
        X, Y = to_map(world.lon, world.lat, yc)
        ax.scatter(X, Y, s=0.08, color=FAINT, lw=0, zorder=1, rasterized=True)
        lon, lat = s.lon.to_numpy(), s.lat.to_numpy()
        X, Y = to_map(lon, lat, yc)
        jump = np.abs(np.diff(lon)) > 180  # don't draw a line across the date line
        seg = np.split(np.arange(len(lon)), np.flatnonzero(jump) + 1)
        for g in seg:
            ax.plot(X[g], Y[g], color=col, lw=0.5, alpha=0.75, zorder=2)
        ax.scatter([X[0]], [Y[0]], s=28, color=INK, zorder=5)
        ax.text(MX0 + MW / 2, yc - MH / 2 - 0.08, "its path over the Earth (dot: the start)", fontsize=10, color=MUTED, ha="center", va="top")

    def arrow(x0, x1, y, col=MUTED):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color=col, lw=2.2))

    TX0, TX1 = 4.05, 10.45
    rows = [(5.95, "The curious wanderer", sc, pick_c, CUR, "each weighted by how interesting\nit was when met (bigger = shown to the GAN more often)"),
            (2.85, "The random walk (the Null)", sn, pick_n, NUL, "all weighted equally")]
    for yc, name, s, pick, col, wtxt in rows:
        ax.text(0.5, yc + 1.05, name, fontsize=17, weight="demibold", color=col, va="center")
        path(yc, s, col)
        arrow(3.6, 3.95, yc)
        gap = 0.07
        if col == CUR:
            sz = np.array([np.clip(0.62 + 0.22 * np.log(float(w[k])), 0.38, 1.15) for k in pick])
        else:
            sz = np.full(len(pick), 0.62)
        sz *= min(1.0, (TX1 - TX0 - gap * (len(pick) - 1)) / sz.sum())
        x = TX0
        for k, z in zip(pick, sz):
            ax.imshow(tiles[int(k)], extent=(x, x + z, yc - z / 2, yc + z / 2), zorder=3)
            ax.add_patch(mpatches.Rectangle((x, yc - z / 2), z, z, fill=False, ec="white", lw=0.8, zorder=4))
            x += z + gap
        ax.text(TX0, yc - 0.72, "10,000 tiles from the path, " + wtxt, fontsize=11, color=MUTED, va="top", linespacing=1.15)
        arrow(10.6, 11.1, yc)
        ax.add_patch(mpatches.FancyBboxPatch((11.2, yc - 0.55), 1.5, 1.1, boxstyle="round,pad=0.02,rounding_size=0.15",
                                             fc="white", ec=col, lw=2.2, zorder=3))
        ax.text(11.95, yc + 0.12, "GAN", fontsize=20, weight="bold", ha="center", va="center", color=col, zorder=4)
        ax.text(11.95, yc - 0.28, "StyleGAN2-ADA", fontsize=9.5, ha="center", va="center", color=MUTED, zorder=4)
        arrow(12.8, 13.25, yc)
        for i, im in enumerate(fakes[col]):
            xx = 13.35 + i * 0.74
            ax.imshow(im, extent=(xx, xx + 0.66, yc - 0.33, yc + 0.33), zorder=3, interpolation="lanczos")
            ax.add_patch(mpatches.Rectangle((xx, yc - 0.33), 0.66, 0.66, fill=False, ec=col, lw=1.6, zorder=4))
        ax.text(14.42, yc - 0.48, "new, invented tiles", fontsize=11, color=MUTED, ha="center", va="top")

    ax.text(11.95, 4.4, "A generator learns to make tiles\nthat a critic cannot tell apart\nfrom its training tiles.\n"
            "Same settings for both GANs.", fontsize=10.5, color=MUTED, ha="center", va="center", linespacing=1.15)
    ax.annotate("", xy=(15.72, 2.85 - 0.05), xytext=(15.72, 5.95 + 0.05), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.5))
    ax.text(15.72, 4.4, "compare", fontsize=12, weight="demibold", rotation=90, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none"))
    ax.text(0.5, 0.95, "The question: do the two invented worlds differ? Do they lean towards the planet, or towards the apparatus "
            "(stripes, clouds, missing data)?", fontsize=13, va="center")
    ax.text(0.5, 0.3, f"Paths and tiles: dry runs {a.walk} (curious and Null, same start in the Sahara; grey: every cell Landsat 1 imaged). "
            f"Tile sizes show the curious weights, computed as in the GAN brief on the dry run (ESS = 0.5 N, tau = {tau:.2f}).\n"
            "Invented tiles: G1 samples from each GAN's final snapshot (3,840 kimg), the first three of each sample strip.", fontsize=8.5, color=MUTED, va="center", linespacing=1.3)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG)
    print(out, "tau", round(tau, 3), "w range shown", [round(float(w[k]), 2) for k in pick_c])


if __name__ == "__main__":
    main()
