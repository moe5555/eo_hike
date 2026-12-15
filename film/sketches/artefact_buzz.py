"""Artefact buzz: the instrument's line defects animated, the rest of the image still (a sketch for the film, not a measure).

    python film/sketches/artefact_buzz.py runs/landsat1/dryrun/curious/w002 --steps 1000 1296 1535

The image is the one view as the walker sees it (Landsat1ClockStore.get_lowres, 256 px CIR). It is split into
    base      the vertical 5 px median per channel (the scan lines run near-horizontally across the tile, so they fall out of it)
    residual  view - base: the lines, plus some fine real structure
and a soft weight w = smoothstep(|residual| from LO to HI, in 0-255 units, over the three channels) keeps the strong deviations,
that is the lines. Only w * residual moves; every frame is view - w*r + w*T(r), so where T is the identity the frame is the view
exactly. This is the film's line mask, after e10's stripe measure (|DN - vertical 5 px median| > 25) but on the rendered view, not
DN: it is not the quirk measure of the logs. The unit of animation is one scan line: the tile's lines are straight and parallel, so
their slope is found per tile (line_ids) and every pixel gets the index of the native line (256/178 px wide) it lies on.

Animations (T, per scan line, random phases from --seed):
    buzz     gain flicker: each line's residual is scaled by 1 + A * noise(t) (low-passed white noise, ~8-12 Hz), so lines
             hum, flare and briefly sink toward the base
    hue      chromatic hum: each line's residual vector rotates around the grey axis (magenta -> yellow -> cyan ...), at its own
             rate; the lines keep their strength and change colour
    crawl    each line's residual slides along the line, back and forth, the dashes travelling on their line like signals on a wire.
             Where a dash leaves, the base shows
    sweep    the scanner: a front runs west to east (the MSS mirror swept across track); lines flare as it passes and settle back

Writes film/renders/artefact_buzz/<run>/: <anim>_<steps>.mp4 (hard cuts between tiles), grid_<steps>.mp4 (the four side by side), masks_<steps>.png.
Set by hand: the split, LO/HI, the line slope search, every animation and its rates. Nothing here comes from the walker but the tiles it chose.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402

ANIMS = ("buzz", "hue", "crawl", "sweep")


LINE_PX = 256 / 178  # one native MSS line in the walker's 256 px view


def line_ids(mag: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Scan-line index per pixel: the tile's lines are straight and parallel, at slope s (rows per column). s and the phase are
    those whose bins of one native line width make the residual's per-line means vary most (the lines fall into single bins)."""
    H, W = mag.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    best = (-1.0, 0.0, 0.0)
    for sl in np.arange(-0.5, 0.5001, 0.005):
        u = (yy - sl * xx) / LINE_PX
        for ph in np.arange(0, 1, 0.1):
            ids = np.floor(u + ph).astype(int).ravel()
            ids -= ids.min()
            n = np.bincount(ids)
            m = np.bincount(ids, mag.ravel()) / np.maximum(n, 1)
            ok = n > 20
            score = np.average((m[ok] - np.average(m[ok], weights=n[ok])) ** 2, weights=n[ok])
            if score > best[0]:
                best = (score, sl, ph)
    _, sl, ph = best
    ids = np.floor((yy - sl * xx) / LINE_PX + ph).astype(int)
    return ids - ids.min() + 1, float(sl), float(ph)


def split(view: np.ndarray, lo: float, hi: float):
    v = view.astype(np.float32)
    base = np.stack([median_filter(v[..., c], size=(5, 1), mode="nearest") for c in range(3)], -1)
    r = v - base
    mag = np.sqrt((r ** 2).sum(-1))
    x = np.clip((mag - lo) / (hi - lo), 0, 1)
    w = (x * x * (3 - 2 * x))[..., None]
    lab, slope, _ = line_ids(mag)
    return v, r, w, lab, int(lab.max()), slope


class Anim:
    def __init__(self, view: np.ndarray, a, rng: np.random.Generator) -> None:
        self.v, self.r, self.w, self.lab, self.n, self.slope = split(view, a.lo, a.hi)
        self.wr = self.w * self.r
        self.H, self.W = self.lab.shape
        self.rng, self.fps = rng, a.fps
        n = self.n + 1  # line ids start at 1
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.rate = rng.uniform(0.15, 0.6, n)  # hue: turns per second
        self.speed = rng.uniform(4, 14, n) * rng.choice([-1, 1], n)  # crawl: px per second
        self.amp = rng.uniform(6, 24, n)  # crawl: px
        self.noise = np.zeros(n)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.yy, self.xx = yy, xx

    def per_px(self, vals: np.ndarray) -> np.ndarray:
        return vals[self.lab][..., None]

    def frame(self, kind: str, t: float, a) -> np.ndarray:
        v, wr = self.v, self.wr
        if kind == "buzz":
            # AR(1) noise per line: white noise low-passed to a hum, plus rare deep sinks
            self.noise = 0.55 * self.noise + 0.45 * self.rng.normal(0, 1.6, self.noise.shape)
            g = 1 + a.buzz_amp * self.noise
            g[self.rng.random(g.shape) < 0.02] = 0.1
            g[0] = 1
            out = v + wr * (self.per_px(g) - 1)
        elif kind == "hue":
            th = self.per_px(self.phase + 2 * np.pi * self.rate * t)[..., 0]
            k = np.full(3, 1 / np.sqrt(3), np.float32)
            c, s = np.cos(th)[..., None], np.sin(th)[..., None]
            rot = wr * c + np.cross(k, wr) * s + k * (wr @ k)[..., None] * (1 - c)  # Rodrigues around the grey axis
            out = v - wr + rot
        elif kind == "crawl":
            # each line's residual slides along the line (dx columns, dx * slope rows), sampled bilinearly from the same line
            k = self.lab
            dx = (self.amp * np.sin(self.phase + t * self.speed / self.amp))[k]
            src_x, src_y = self.xx - dx, self.yy - dx * self.slope
            moved = np.stack([map_coordinates(wr[..., c], [src_y, src_x], order=1, mode="constant") for c in range(3)], -1)
            out = v - wr + moved
        else:  # sweep
            per = a.sweep_period
            xf = ((t % per) / per) * (self.W + 3 * a.sweep_tail) - a.sweep_tail
            x = np.arange(self.W, dtype=np.float32)
            behind = xf - x
            g = 1 + a.sweep_amp * np.where(behind >= 0, np.exp(-np.maximum(behind, 0) / a.sweep_tail), np.exp(np.minimum(behind, 0) / 3.0))
            out = v + wr * (g[None, :, None] - 1)
        return np.clip(out, 0, 255).astype(np.uint8)


def enlarge(f: np.ndarray, s: int) -> np.ndarray:
    return np.kron(f, np.ones((s, s, 1), np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", type=int, nargs="+", default=[1000, 1296, 1535])
    ap.add_argument("--anims", nargs="+", choices=ANIMS, default=list(ANIMS))
    ap.add_argument("--secs", type=float, default=5.0, help="per tile")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lo", type=float, default=10.0)
    ap.add_argument("--hi", type=float, default=28.0)
    ap.add_argument("--buzz_amp", type=float, default=0.6)
    ap.add_argument("--sweep_period", type=float, default=1.6)
    ap.add_argument("--sweep_tail", type=float, default=40.0)
    ap.add_argument("--sweep_amp", type=float, default=1.5)
    a = ap.parse_args()

    st = pd.read_parquet(a.run / "steps.parquet").set_index("step").loc[a.steps]
    store = Landsat1ClockStore()
    views = [store.get_lowres(int(k)) for k in st.image_key]
    out = renders("artefact_buzz", a.run)
    out.mkdir(exist_ok=True)
    tag = "-".join(map(str, a.steps))

    # masks: view, line weight, scan lines
    s, pad = 256, 6
    sheet = Image.new("RGB", (3 * s + 4 * pad, len(views) * (s + pad + 14) + pad))
    d = ImageDraw.Draw(sheet)
    for i, (vw, step) in enumerate(zip(views, a.steps)):
        _, _, w, lab, n, slope = split(vw, a.lo, a.hi)
        y = pad + i * (s + pad + 14)
        rgb = np.random.default_rng(1).integers(60, 255, (n + 1, 3)).astype(np.uint8)
        rgb[0] = 0
        for j, im in enumerate([vw, np.repeat((w * 255).astype(np.uint8), 3, -1), (rgb[lab] * w).astype(np.uint8)]):
            sheet.paste(Image.fromarray(im), (pad + j * (s + pad), y + 14))
        r = st.loc[step]
        d.text((pad, y), f"step {step}  {r.grid_cell}  {pd.Timestamp(r.tile_date):%Y-%m-%d}  line weight {w.mean():.3f}  lines {n}  slope {slope:+.3f}", fill=(200, 200, 200))
    sheet.save(out / f"masks_{tag}.png")

    nf = int(a.secs * a.fps)
    half = a.scale // 2 or 1
    grid = Writer(out / f"grid_{tag}.mp4", 2 * 256 * half, a.fps, a.crf)
    writers = {k: Writer(out / f"{k}_{tag}.mp4", 256 * a.scale, a.fps, a.crf) for k in a.anims}
    for i, vw in enumerate(views):
        anims = {k: Anim(vw, a, np.random.default_rng([a.seed, i, j])) for j, k in enumerate(a.anims)}
        for f in range(nf):
            t = f / a.fps
            frames = {k: anims[k].frame(k, t, a) for k in a.anims}
            for k, fr in frames.items():
                writers[k].put(enlarge(fr, a.scale))
            tiles = [enlarge(frames.get(k, vw), half) for k in ANIMS]
            grid.put(np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0))
    for w in [*writers.values(), grid]:
        w.close()
    for k in a.anims:
        print(out / f"{k}_{tag}.mp4")
    print(out / f"grid_{tag}.mp4", out / f"masks_{tag}.png", sep="\n")


if __name__ == "__main__":
    main()
