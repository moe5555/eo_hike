"""Rhymes: a walk in the embedding world (experiment 19) read as a chain of visual rhymes across the planet. Stills.

    python film/sketches/rhymes.py runs/landsat1/e19_curious_s2 [--n 24]   # -> film/renders/rhymes/<run>/

In the embedding world every step joins two tiles that are near in the map (the frozen glance autoencoder) and, almost always, far
apart on the planet and in the mission: a lake district one summer "is" a coast four years later. The walk never sees latitude or
longitude; this sketch puts them back, to show what the map holds together.

rhyme_map.png: the planet in the Equal Earth projection, drawn only by the archive: each of the ~300k pool tiles is a dot at its cell, in
the tile's own mean colour in the one view (so cloud and snow are pale, the 1977 band olive, vegetation red, sea dark blue); no
coastlines, no graticule. Over it, every step of the walk as a great-circle thread from the tile left to the tile taken, in the hue of
the tile it arrives at, stronger the nearer the two are in the map; where threads cross they add up and glow. The dots of the walk's own tiles are marked.

rhymes_book.png: the n strongest rhymes of the walk, as diptychs in walk order. Strength = distance on the ground / angle in the map
(far apart on the planet, near in the map). Each pair: the two tiles in the one view as the walker saw them, their coordinates and
acquisition dates, the distance, the years between them and the angle in the map.

archive_years.png (--archive, no run): the archive's Earth year by year, 1972-1977, six panels drawn only by that year's pool tiles in
their own mean colour, with the year's tile count: where Landsat 1 looked, and how its eye changed (the coverage after 1974, the olive
planet of the uncalibrated 1977 green band).

Display only: nothing here feeds a walk or a readout. Set by hand: the projection, the colours of the threads, the strength measure, n.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import landsat1_embed as E  # noqa: E402
from film.sketches import renders  # noqa: E402

W_MAP = 3840
PAD = 60
BG = np.array([8, 8, 10], float)
THREAD = np.array([255, 226, 170], float)  # pale gold
FONT_SANS = "/System/Library/Fonts/Avenir Next.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"


def font(path: str, size: int, index: int = 0):
    try:
        return ImageFont.truetype(path, size, index=index)
    except OSError:
        return ImageFont.load_default()


# -- Equal Earth (Savric, Patterson, Jenny 2018) ------------------------------------------------------------------------------
A1, A2, A3, A4, M = 1.340264, -0.081106, 0.000893, 0.003796, np.sqrt(3) / 2
X_MAX, Y_MAX = 2.7066299, 1.3173627


def equal_earth(lat, lon):
    phi, lam = np.radians(lat), np.radians(lon)
    th = np.arcsin(M * np.sin(phi))
    x = 2 * np.sqrt(3) * lam * np.cos(th) / (3 * (9 * A4 * th**8 + 7 * A3 * th**6 + 3 * A2 * th**2 + A1))
    y = A4 * th**9 + A3 * th**7 + A2 * th**3 + A1 * th
    return x, y


class Frame:
    def __init__(self, w: int):
        self.s = (w - 2 * PAD) / (2 * X_MAX)
        self.w, self.h = w, int(2 * Y_MAX * self.s + 2 * PAD)

    def px(self, lat, lon):
        x, y = equal_earth(np.asarray(lat, float), np.asarray(lon, float))
        return PAD + (x + X_MAX) * self.s, PAD + (Y_MAX - y) * self.s


def great_circle(la1, lo1, la2, lo2, n: int) -> tuple[np.ndarray, np.ndarray]:
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    a, b = xyz(la1, lo1), xyz(la2, lo2)
    om = np.arccos(np.clip(a @ b, -1, 1))
    t = np.linspace(0, 1, n)[:, None]
    p = a * (1 - t) + b * t if om < 1e-6 else (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)
    return np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1))), np.degrees(np.arctan2(p[:, 1], p[:, 0]))


def tile_colours():
    """Pool rows with a glance, and each one's mean colour in the one view (from the 32 px glances the map was trained on)."""
    pool = pd.read_parquet(E.POOL_PQ)
    G = np.load(E.GLANCES, mmap_mode="r")
    ok = np.load(E.GLANCES.parent / "glances_ok.npy")
    col = np.zeros((len(pool), 3), np.float32)
    for i in range(0, len(pool), 20000):
        col[i : i + 20000] = G[i : i + 20000].reshape(-1, 32 * 32, 3).mean(1)
    return pool[ok].reset_index(drop=True), col[ok], (lambda rows: col[np.asarray(rows)])


def rhyme_map(s: pd.DataFrame, s0: dict, pool: pd.DataFrame, col: np.ndarray, col_of, out: Path, title: str) -> None:
    F = Frame(W_MAP)
    acc, cnt = np.zeros((F.h, F.w, 3)), np.zeros((F.h, F.w))
    x, y = F.px(pool.lat.to_numpy(), pool.lon.to_numpy())
    xi, yi = np.clip(x.astype(int), 0, F.w - 1), np.clip(y.astype(int), 0, F.h - 1)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):  # 2 x 2 px splats
        np.add.at(acc, (np.clip(yi + dy, 0, F.h - 1), np.clip(xi + dx, 0, F.w - 1)), col)
        np.add.at(cnt, (np.clip(yi + dy, 0, F.h - 1), np.clip(xi + dx, 0, F.w - 1)), 1)
    mean = np.where(cnt[..., None] > 0, acc / np.maximum(cnt, 1)[..., None], 0)
    a = np.clip(np.log1p(cnt) / np.log1p(3), 0, 1)[..., None] * 0.95  # the archive
    img = BG * (1 - a) + np.clip(mean * 1.25, 0, 255) * a
    # threads: great circles from the tile left to the tile taken, each in the colour of the tile it arrives at (brightened), stronger
    # the smaller the angle in the map; densities add up and are tone-mapped, so crossings glow without burning out
    th = np.zeros((F.h, F.w, 3))
    lat, lon, ang = s.lat.to_numpy(), s.lon.to_numpy(), s.angle_step_deg.to_numpy()
    lat0, lon0 = np.r_[s0['lat'], lat[:-1]], np.r_[s0['lon'], lon[:-1]]
    wgt = np.clip((70.0 - ang) / 60.0, 0.15, 1.0)
    tc = col_of(s.row.to_numpy())
    tc = 0.35 * THREAD + 0.65 * tc / np.maximum(tc.max(1, keepdims=True), 1) * 255  # the arriving tile's hue, at full value, warmed
    for i in range(len(s)):
        gl, go = great_circle(lat0[i], lon0[i], lat[i], lon[i], 600)
        px, py = F.px(gl, go)
        jump = np.r_[False, np.abs(np.diff(go)) > 180]  # the dateline: break the thread there
        seg = np.cumsum(jump)
        for k in np.unique(seg):
            m = seg == k
            if m.sum() < 2:
                continue
            L = int(np.hypot(np.diff(px[m]), np.diff(py[m])).sum()) + 2
            xs = np.interp(np.linspace(0, m.sum() - 1, L), np.arange(m.sum()), px[m])
            ys = np.interp(np.linspace(0, m.sum() - 1, L), np.arange(m.sum()), py[m])
            ok = (xs >= 0) & (xs < F.w) & (ys >= 0) & (ys < F.h)
            np.add.at(th, (ys[ok].astype(int), xs[ok].astype(int)), wgt[i] * tc[i] / 255.0)
    dens = th.max(2, keepdims=True)
    hue = th / np.maximum(dens, 1e-9)
    glow = gaussian_filter(dens[..., 0], 2.5)[..., None]
    light = 1 - np.exp(-(0.33 * dens + 1.2 * glow))
    img = img * (1 - 0.92 * light) + 255 * hue * light
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    tx, ty = F.px(lat, lon)
    for xx, yy in zip(tx, ty):
        d.ellipse([xx - 2, yy - 2, xx + 2, yy + 2], outline=(255, 244, 225), width=1)
    sx, sy = F.px(np.array([s0['lat']]), np.array([s0['lon']]))
    d.ellipse([sx[0] - 7, sy[0] - 7, sx[0] + 7, sy[0] + 7], outline=(255, 255, 255), width=2)
    d.text((PAD, F.h - PAD + 8), title, fill=(170, 170, 170), font=font(FONT_SANS, 26))
    im.save(out / "rhyme_map.png")
    print(out / "rhyme_map.png")


def paint(F: Frame, lat, lon, col, alpha: float = 0.95) -> np.ndarray:
    acc, cnt = np.zeros((F.h, F.w, 3)), np.zeros((F.h, F.w))
    x, y = F.px(lat, lon)
    xi, yi = np.clip(x.astype(int), 0, F.w - 1), np.clip(y.astype(int), 0, F.h - 1)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        np.add.at(acc, (np.clip(yi + dy, 0, F.h - 1), np.clip(xi + dx, 0, F.w - 1)), col)
        np.add.at(cnt, (np.clip(yi + dy, 0, F.h - 1), np.clip(xi + dx, 0, F.w - 1)), 1)
    mean = np.where(cnt[..., None] > 0, acc / np.maximum(cnt, 1)[..., None], 0)
    a = np.clip(np.log1p(cnt) / np.log1p(3), 0, 1)[..., None] * alpha
    return BG * (1 - a) + np.clip(mean * 1.25, 0, 255) * a


def archive_years(out: Path) -> None:
    pool, col, _ = tile_colours()
    yr = pd.to_datetime(pool.date.astype(str)).dt.year.to_numpy()
    F = Frame(1880)
    gap, head = 40, 120
    im = Image.new("RGB", (2 * F.w + gap + 80, 3 * (F.h + 60) + head + 40), tuple(int(v) for v in BG))
    d = ImageDraw.Draw(im)
    d.text((40, 40), "The archive's Earth, year by year  ·  Landsat 1, 300,000 tiles drawn at random from its acquisitions, each in its own colour",
           fill=(220, 216, 208), font=font(FONT_SANS, 30))
    for k, y in enumerate(range(1972, 1978)):
        m = yr == y
        img = paint(F, pool.lat.to_numpy()[m], pool.lon.to_numpy()[m], col[m])
        x0, y0 = 40 + (k % 2) * (F.w + gap), head + (k // 2) * (F.h + 60)
        im.paste(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), (x0, y0))
        d.text((x0 + PAD, y0 + F.h - 10), f"{y}   ·   {m.sum():,} tiles", fill=(200, 200, 200), font=font(FONT_SANS, 26))
    im.save(out / "archive_years.png")
    print(out / "archive_years.png")


def fmt_ll(la: float, lo: float) -> str:
    return f"{abs(la):.2f}°{'N' if la >= 0 else 'S'}  {abs(lo):.2f}°{'E' if lo >= 0 else 'W'}"


def fmt_date(d: str) -> str:
    return pd.Timestamp(d).strftime("%-d %B %Y")


def book(s: pd.DataFrame, s0: dict, out: Path, n: int, title: str) -> None:
    st = E.store(8)
    keys0 = np.r_[s0['key'], s.key.to_numpy()[:-1]]
    lat0, lon0 = np.r_[s0['lat'], s.lat.to_numpy()[:-1]], np.r_[s0['lon'], s.lon.to_numpy()[:-1]]
    date0 = np.concatenate([[s0['date']], s.date.astype(str).to_numpy()[:-1]])
    strength = s.km_step.to_numpy() / np.maximum(s.angle_step_deg.to_numpy(), 1e-3)
    pick = np.sort(np.argsort(-strength)[:n])
    arrs, _, _ = st.get_many(sorted({int(k) for k in np.r_[keys0[pick], s.key.to_numpy()[pick]]}), timeout=600.0)
    T, G, CAP, COLS = 300, 10, 96, 3
    cw, ch = 2 * T + G, T + CAP
    gx, gy = 70, 60
    rows = int(np.ceil(len(pick) / COLS))
    im = Image.new("RGB", (COLS * cw + (COLS - 1) * gx + 2 * 90, rows * ch + (rows - 1) * gy + 230), (10, 10, 12))
    d = ImageDraw.Draw(im)
    d.text((90, 60), title, fill=(232, 228, 220), font=font(FONT_SANS, 44, 2))
    d.text((90, 120), "far apart on the planet, near in the map: the walk's strongest steps, in walk order", fill=(150, 150, 150),
           font=font(FONT_SANS, 26))
    fm, fs = font(FONT_MONO, 17), font(FONT_SANS, 19)
    for c, i in enumerate(pick):
        x, y = 90 + (c % COLS) * (cw + gx), 200 + (c // COLS) * (ch + gy)
        for j, (k, la, lo, dt) in enumerate(((keys0[i], lat0[i], lon0[i], date0[i]), (s.key.iloc[i], s.lat.iloc[i], s.lon.iloc[i], s.date.iloc[i]))):
            a = arrs.get(int(k))
            if a is not None:
                im.paste(Image.fromarray(a).resize((T, T), Image.Resampling.LANCZOS), (x + j * (T + G), y))
            d.text((x + j * (T + G), y + T + 8), fmt_ll(la, lo), fill=(205, 205, 205), font=fm)
            d.text((x + j * (T + G), y + T + 30), fmt_date(str(dt)), fill=(150, 150, 150), font=fm)
        yrs = abs((pd.Timestamp(s.date.iloc[i]) - pd.Timestamp(str(date0[i]))).days) / 365.25
        d.text((x, y + T + 58), f"step {int(s.step.iloc[i]) + 1}   ·   {s.km_step.iloc[i]:,.0f} km   ·   {yrs:.1f} years   ·   "
               f"{s.angle_step_deg.iloc[i]:.1f}° in the map", fill=(230, 210, 160), font=fs)
    im.save(out / "rhymes_book.png")
    print(out / "rhymes_book.png", len(pick))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--archive", action="store_true", help="the archive's Earth year by year (no run)")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--only", choices=("map", "book"), default=None)
    a = ap.parse_args()
    if a.archive:
        out = ROOT / "film" / "renders" / "rhymes" / "archive"
        out.mkdir(parents=True, exist_ok=True)
        return archive_years(out)
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    s = pd.read_parquet(run / "steps.parquet").sort_values("step").reset_index(drop=True)
    import json

    meta = json.loads((run / "meta.json").read_text())
    pool = pd.read_parquet(E.POOL_PQ)
    r0 = int(np.flatnonzero(pool.key.to_numpy() == meta["start_key"])[0])
    s0 = {"key": meta["start_key"], "lat": float(pool.lat[r0]), "lon": float(pool.lon[r0]), "date": str(pool.date[r0])}
    walker = {"softmax": "curious", "uniform": "Null", "argmax": "curious, argmax"}.get(meta.get("choice", "softmax"), "")
    title = f"Rhymes  ·  e19 {walker}, seed {meta['seed']}  ·  {len(s):,} steps through the map, threads on the planet"
    out = renders("rhymes", run)
    if a.only in (None, "map"):
        p, c, col_of = tile_colours()
        rhyme_map(s, s0, p, c, col_of, out, title)
    if a.only in (None, "book"):
        book(s, s0, out, a.n, f"Rhymes  ·  e19 {walker}, seed {meta['seed']}")


if __name__ == "__main__":
    main()
