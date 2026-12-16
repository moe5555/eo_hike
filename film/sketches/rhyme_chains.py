"""Rhyme chains: a film of a walk in the embedding world (experiment 19), each step a match dissolve between two look-alike tiles,
while its thread crosses the planet. Moving image to rhymes.py's stills.

    python film/sketches/rhyme_chains.py runs/landsat1/e19_curious_s2                  # -> film/renders/rhyme_chains/<run>/rhyme_chains.mp4
    python film/sketches/rhyme_chains.py runs/landsat1/e19_curious_s2 --half           # 1920 x 1080 preview
    python film/sketches/rhyme_chains.py runs/landsat1/e19_curious_s2 --chains 880:903,10:33

The frame is split. Left: the tile the walker stands on, in the one view, enlarged by an integer nearest-neighbour factor (7 x at 4K);
at each step it dissolves into the tile taken, which the map holds near and the planet puts thousands of kilometres and often years
away. Right: the planet drawn only by the archive (rhymes.py), dimmed; during the dissolve the step's great circle is drawn from the
tile left to the tile taken, a bright head travelling with the dissolve; the chain's earlier threads stay as embers. Under it, the two
places and dates, the distance, the years and the angle in the map; at the bottom, the chain so far as a strip of small tiles.

A chain is a window of K consecutive steps. By default the N windows with the highest summed rhyme strength (km on the ground / degrees
in the map, the measure of the book of rhymes), chosen greedily without overlap and shown in walk order; --chains names them by hand.
Each chain opens on a black card with its steps.

Display only: nothing here feeds a walk or a readout. Set by hand: the layout, the timing, the dimming, the strength measure, K and N.
The walk (which tiles follow which) is the walker's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import landsat1_embed as E  # noqa: E402
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer, smoothstep  # noqa: E402
from film.sketches.rhymes import BG, FONT_MONO, FONT_SANS, Frame, font, fmt_date, fmt_ll, great_circle, paint, tile_colours  # noqa: E402

GOLD = np.array([255, 226, 170], float)


def pick_chains(s: pd.DataFrame, k: int, n: int) -> list[tuple[int, int]]:
    """The n non-overlapping windows of k steps with the highest summed strength, in walk order (row indices, inclusive)."""
    st = s.km_step.to_numpy() / np.maximum(s.angle_step_deg.to_numpy(), 1e-3)
    c = np.convolve(st, np.ones(k), "valid")
    taken: list[tuple[int, int]] = []
    for i in np.argsort(-c):
        if all(i + k <= a or i > b for a, b in taken):
            taken.append((int(i), int(i) + k - 1))
        if len(taken) == n:
            break
    return sorted(taken)


class Layout:
    def __init__(self, h: int):
        self.sc = sc = h / 2160
        self.W, self.H = int(round(3840 * sc)) // 2 * 2, h // 2 * 2
        self.T = int(round(256 * 7 * sc))  # the tile, 7 x at 4K
        self.tx, self.ty = int(150 * sc), (self.H - self.T) // 2
        self.mx = int(2110 * sc)
        self.F = Frame(int(1600 * sc))
        self.my = self.ty
        self.cap_y = self.my + self.F.h + int(40 * sc)
        self.th = int(96 * sc)  # strip thumbnails
        self.strip_y = self.ty + self.T - self.th


def thread_px(F: Frame, la0, lo0, la1, lo1) -> list[tuple[np.ndarray, np.ndarray]]:
    """The great circle as dense pixel runs, broken at the dateline; with the fraction along the whole arc for each pixel."""
    gl, go = great_circle(la0, lo0, la1, lo1, 800)
    px, py = F.px(gl, go)
    t = np.linspace(0, 1, len(gl))
    jump = np.r_[False, np.abs(np.diff(go)) > 180]
    seg = np.cumsum(jump)
    out = []
    for k in np.unique(seg):
        m = seg == k
        if m.sum() < 2:
            continue
        L = int(np.hypot(np.diff(px[m]), np.diff(py[m])).sum()) * 2 + 2
        u = np.linspace(0, m.sum() - 1, L)
        xs, ys, ts = (np.interp(u, np.arange(m.sum()), v[m]) for v in (px, py, t))
        ok = (xs >= 0) & (xs < F.w) & (ys >= 0) & (ys < F.h)
        out.append((np.c_[ys[ok].astype(int), xs[ok].astype(int)], ts[ok]))
    return out


def stamp(layer: np.ndarray, runs, upto: float, colour: np.ndarray, w: float = 1.0, wide: bool = False) -> None:
    h, wd = layer.shape[:2]
    for yx, ts in runs:
        m = ts <= upto
        for dy, dx in ((0, 0), (1, 0), (0, 1)) if wide else ((0, 0),):  # 2 px at 4K
            np.add.at(layer, (np.minimum(yx[m, 0] + dy, h - 1), np.minimum(yx[m, 1] + dx, wd - 1)), w * colour / 255.0)


def head_xy(runs, at: float):
    best = None
    for yx, ts in runs:
        if len(ts) and ts[0] <= at:
            j = int(np.searchsorted(ts, at, side="right")) - 1
            best = yx[max(j, 0)]
    return best


def tone(layer: np.ndarray, sc: float) -> tuple[np.ndarray, np.ndarray]:
    dens = layer.max(2, keepdims=True)
    hue = layer / np.maximum(dens, 1e-9)
    glow = gaussian_filter(dens[..., 0], 2.5 * max(sc, 0.5))[..., None]
    light = 1 - np.exp(-(0.9 * dens + 1.6 * glow))
    return hue, light


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--k", type=int, default=24, help="steps per chain")
    ap.add_argument("--n", type=int, default=6, help="chains")
    ap.add_argument("--chains", default=None, help="by hand: first:last steps (as numbered on screen), comma-separated")
    ap.add_argument("--dissolve", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=0.6)
    ap.add_argument("--card", type=float, default=2.5)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--half", action="store_true", help="1920 x 1080 preview")
    a = ap.parse_args()

    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    s = pd.read_parquet(run / "steps.parquet").sort_values("step").reset_index(drop=True)
    meta = json.loads((run / "meta.json").read_text())
    walker = {"softmax": "curious", "uniform": "Null", "argmax": "curious, argmax"}.get(meta.get("choice", "softmax"), "")
    if a.chains:
        chains = [(int(p.split(":")[0]) - 1, int(p.split(":")[1]) - 1) for p in a.chains.split(",")]
    else:
        chains = pick_chains(s, a.k, a.n)
    print("chains (steps as on screen):", [(i + 1, j + 1) for i, j in chains], flush=True)

    pool, col, col_of = tile_colours()
    r0 = int(np.flatnonzero(pool.key.to_numpy() == meta["start_key"])[0])
    prev = pd.DataFrame({"key": np.r_[meta["start_key"], s.key.to_numpy()[:-1]], "lat": np.r_[pool.lat[r0], s.lat.to_numpy()[:-1]],
                         "lon": np.r_[pool.lon[r0], s.lon.to_numpy()[:-1]],
                         "date": np.concatenate([[str(pool.date[r0])], s.date.astype(str).to_numpy()[:-1]])})
    keys = sorted({int(k) for i, j in chains for k in np.r_[prev.key.to_numpy()[i : j + 1], s.key.to_numpy()[i : j + 1]]})
    arrs, _, _ = E.store(8).get_many(keys, timeout=900.0)
    print(f"tiles {len(arrs)}/{len(keys)}", flush=True)

    Lo = Layout(1080 if a.half else 2160)
    F, sc = Lo.F, Lo.sc
    base_map = paint(F, pool.lat.to_numpy(), pool.lon.to_numpy(), col, alpha=0.55) * 0.75 + BG * 0.25
    blank = np.zeros((Lo.T, Lo.T, 3), np.float32)

    def tile(k) -> np.ndarray:
        t = arrs.get(int(k))
        if t is None:
            return blank
        return np.asarray(Image.fromarray(t).resize((Lo.T, Lo.T), Image.Resampling.NEAREST), np.float32)

    def thumb(k) -> Image.Image:
        t = arrs.get(int(k))
        return Image.fromarray(t if t is not None else np.zeros((256, 256, 3), np.uint8)).resize((Lo.th, Lo.th), Image.Resampling.LANCZOS)

    f_t, f_c, f_m, f_s = font(FONT_SANS, int(40 * sc), 2), font(FONT_SANS, int(30 * sc)), font(FONT_MONO, int(26 * sc)), font(FONT_SANS, int(24 * sc))
    out = renders("rhyme_chains", run) / ("rhyme_chains_half.mp4" if a.half else "rhyme_chains.mp4")
    w = Writer(out, (Lo.W, Lo.H), a.fps, a.crf)
    black = np.zeros((Lo.H, Lo.W, 3), np.uint8)
    canvas = np.broadcast_to(BG.astype(np.uint8), (Lo.H, Lo.W, 3))  # the map's own ground, so its panel has no edge

    def card(lines: list[tuple[str, object, tuple]], secs: float) -> None:
        im = Image.fromarray(black.copy())
        d = ImageDraw.Draw(im)
        y = Lo.H // 2 - int(60 * sc) * len(lines) // 2
        for text, f, fill in lines:
            x = (Lo.W - d.textlength(text, font=f)) // 2
            d.text((x, y), text, fill=fill, font=f)
            y += int(64 * sc)
        fr = np.asarray(im)
        n = int(secs * a.fps)
        for i in range(n):  # fade in and out over 0.5 s
            g = min(1.0, i / (0.5 * a.fps), (n - 1 - i) / (0.5 * a.fps))
            w.put((fr * max(g, 0.0)).astype(np.uint8))

    title = f"Rhyme chains  ·  e19 {walker}, seed {meta['seed']}"
    card([(title, f_t, (232, 228, 220)), ("each step joins two tiles near in the map; the planet puts them far apart", f_c, (150, 150, 150))], 4.0)
    n_d, n_h = int(round(a.dissolve * a.fps)), int(round(a.hold * a.fps))
    total = 0
    for c, (i0, i1) in enumerate(chains):
        d0, d1 = pd.Timestamp(prev.date[i0]), pd.Timestamp(s.date.iloc[i1])
        card([(f"chain {c + 1} of {len(chains)}", f_t, (232, 228, 220)),
              (f"steps {i0 + 1}–{i1 + 1}", f_c, (190, 190, 190))], a.card)
        embers = np.zeros((F.h, F.w, 3))
        strip: list[int] = [int(prev.key[i0])]
        for i in range(i0, i1 + 1):
            A, B = tile(prev.key[i]), tile(s.key.iloc[i])
            runs = thread_px(F, prev.lat[i], prev.lon[i], s.lat.iloc[i], s.lon.iloc[i])
            tc = col_of([int(s.row.iloc[i])])[0]
            tc = 0.4 * GOLD + 0.6 * tc / max(tc.max(), 1) * 255
            # the static parts of this step's frames
            im = Image.fromarray(canvas.copy())
            d = ImageDraw.Draw(im)
            x0, y = Lo.mx + int(60 * sc), Lo.cap_y
            yrs = abs((pd.Timestamp(s.date.iloc[i]) - pd.Timestamp(str(prev.date[i]))).days) / 365.25
            d.text((x0, y), f"{fmt_ll(prev.lat[i], prev.lon[i])}   {fmt_date(str(prev.date[i]))}", fill=(170, 170, 170), font=f_m)
            d.text((x0, y + int(40 * sc)), f"{fmt_ll(s.lat.iloc[i], s.lon.iloc[i])}   {fmt_date(str(s.date.iloc[i]))}", fill=(235, 235, 235), font=f_m)
            d.text((x0, y + int(100 * sc)), f"step {i + 1}   ·   {s.km_step.iloc[i]:,.0f} km   ·   {yrs:.1f} years   ·   "
                   f"{s.angle_step_deg.iloc[i]:.1f}° in the map", fill=(230, 210, 160), font=f_c)
            d.text((x0, y + int(150 * sc)), f"chain {c + 1} of {len(chains)}   ·   {title}", fill=(110, 110, 110), font=f_s)
            n_fit = (F.w - int(120 * sc)) // (Lo.th + int(6 * sc))
            for q, k in enumerate(strip[-n_fit:]):
                im.paste(thumb(k), (x0 + q * (Lo.th + int(6 * sc)), Lo.strip_y))
            static = np.asarray(im, np.float32)
            for f in range(n_d + n_h):
                t = smoothstep(np.array(f / max(n_d - 1, 1)))
                fr = static.copy()
                fr[Lo.ty : Lo.ty + Lo.T, Lo.tx : Lo.tx + Lo.T] = A * (1 - t) + B * t
                lay = embers.copy()
                stamp(lay, runs, float(t), tc, wide=sc > 0.75)
                hue, light = tone(lay, sc)
                m = base_map * (1 - 0.92 * light) + 255 * hue * light
                mi = Image.fromarray(np.clip(m, 0, 255).astype(np.uint8))
                md = ImageDraw.Draw(mi)
                r = 6 * sc + 2
                if f < n_d:
                    h = head_xy(runs, float(t))
                    if h is not None:
                        md.ellipse([h[1] - r, h[0] - r, h[1] + r, h[0] + r], fill=(255, 250, 235))
                else:
                    ex, ey = F.px(s.lat.iloc[i], s.lon.iloc[i])
                    md.ellipse([ex - 2 * r, ey - 2 * r, ex + 2 * r, ey + 2 * r], outline=(255, 250, 235), width=max(1, int(2 * sc)))
                fr[Lo.my : Lo.my + F.h, Lo.mx : Lo.mx + F.w] = np.asarray(mi, np.float32)
                w.put(np.clip(fr, 0, 255).astype(np.uint8))
            embers *= 0.86  # earlier threads cool
            stamp(embers, runs, 1.0, tc, 0.7, wide=sc > 0.75)
            strip.append(int(s.key.iloc[i]))
            total += 1
        print(f"chain {c + 1}/{len(chains)} done ({total} steps)", flush=True)
    card([("Landsat 1 MSS, 1972–1978  ·  the map: a frozen glance autoencoder  ·  the walk: experiment 19", f_s, (130, 130, 130))], 3.0)
    w.close()
    print(out)


if __name__ == "__main__":
    main()
