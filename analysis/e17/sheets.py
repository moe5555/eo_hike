"""Experiment 17: what one walk took and what it was offered (Moe 2026-12-11: artistic results first).

    python -m analysis.e17.sheets runs/landsat1/e17_llm_curator_s0 [--offers-step 20]

Writes, beside the run:
- taken.jpg: the 50 tiles taken, in order, 10 per row, as the walker saw them (the one view), labelled step, date and grid cell;
- offers_step<k>.jpg: every offer of one step as a 40 px thumbnail, in the order drawn, the one taken outlined;
- areas.png: the areas the LLM named (circles) and the tiles taken (the path).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from data.landsat1_store import Landsat1TileStore


def font(sz: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", sz)
    except OSError:
        return ImageFont.load_default()


def taken(store, s: pd.DataFrame, out: Path, th: int = 192, cols: int = 10) -> None:
    rows = int(np.ceil(len(s) / cols))
    pad, lab = 6, 34
    W, H = cols * (th + pad) + pad, rows * (th + lab + pad) + pad + 40
    im = Image.new("RGB", (W, H), (18, 18, 18))
    d, f, ft = ImageDraw.Draw(im), font(13), font(20)
    d.text((pad, 10), f"{s.persona.iloc[0]}  ·  the {len(s)} tiles taken, in order", fill=(230, 230, 230), font=ft)
    for i, r in enumerate(s.itertuples()):
        x, y = pad + (i % cols) * (th + pad), 40 + pad + (i // cols) * (th + lab + pad)
        im.paste(Image.fromarray(store.get_lowres(int(r.tile_idx))).resize((th, th), Image.Resampling.LANCZOS), (x, y))
        d.text((x, y + th + 3), f"{r.step + 1}  {r.date}", fill=(220, 220, 220), font=f)
        d.text((x, y + th + 18), f"{r.grid_cell}", fill=(140, 140, 140), font=f)
    im.save(out / "taken.jpg", quality=90)


def offers(store, c: pd.DataFrame, k: int, out: Path, th: int = 40) -> None:
    o = c[c.step == k].reset_index(drop=True)
    cols = int(np.ceil(np.sqrt(len(o))))
    im = Image.new("RGB", (cols * th, int(np.ceil(len(o) / cols)) * th + 30), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((4, 6), f"step {k + 1}: {len(o)} offers, the one taken outlined", fill=(230, 230, 230), font=font(16))
    for i, r in enumerate(o.itertuples()):
        x, y = (i % cols) * th, 30 + (i // cols) * th
        im.paste(Image.fromarray(store.get_lowres(int(r.tile_idx))).resize((th, th), Image.Resampling.BILINEAR), (x, y))
        if r.chosen:
            d.rectangle([x, y, x + th - 1, y + th - 1], outline=(255, 40, 40), width=3)
    im.save(out / f"offers_step{k + 1:02d}.jpg", quality=88)


def areas(s: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), dpi=130)
    for r in s.itertuples():
        dlat = r.area_r_km / 111.2
        ax.add_patch(plt.Circle((r.area_lon, r.area_lat), dlat, fill=False, lw=0.4, alpha=0.25,
                                ec="tab:red" if r.fallback else "0.4"))  # in degrees of latitude: a sketch, not a projection
    ax.plot(s.lon, s.lat, "-", color="0.2", lw=0.6)
    sc = ax.scatter(s.lon, s.lat, c=s.step, cmap="viridis", s=14, zorder=3)
    ax.plot(-103.0225, 43.0679, "k*", ms=10)
    fig.colorbar(sc, label="step")
    ax.set(xlabel="lon", ylabel="lat", title=f"{s.persona.iloc[0]}: areas named (circles, radius in degrees of latitude) and tiles taken")
    ax.set_aspect(1 / np.cos(np.radians(s.lat.mean())))
    fig.tight_layout()
    fig.savefig(out / "areas.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--offers-step", type=int, nargs="*", default=[1, 20])
    a = ap.parse_args()
    run = Path(a.run)
    store = Landsat1TileStore(workers=16, mem_low=2000)
    s, c = pd.read_parquet(run / "steps.parquet"), pd.read_parquet(run / "candidates.parquet")
    taken(store, s, run)
    for k in a.offers_step:
        offers(store, c, k, run)
    areas(s, run)


if __name__ == "__main__":
    main()
