"""WRS wind: a walk drawn on the Landsat 1 Worldwide Reference System, the grid drifting like a wind field. An experiment, not the film.

    python film/sketches/wrs_wind_prep.py runs/landsat1/dryrun/curious/w002          # nir08 greys first (fetches missing tiles)
    python film/sketches/wrs_wind.py runs/landsat1/dryrun/curious/w002               # -> film/renders/wrs_wind/<run>/wrs_wind.mp4
    python film/sketches/wrs_wind.py runs/landsat1/dryrun/curious/w002 --stills 150,450,800   # PNG stills only

The coordinates (after inspiration/Fig2.04_PathRowMap): plate carree. A dot at the centre of every WRS-1 path/row of the archive (day
scenes, descending rows 1-125, median centre over the scenes). Every fifth path and row is a dashed line, numbered at its end. Nothing
here comes from a reference grid: only places the archive holds are drawn.

The wind: the dashes of the path lines march along the descending track; the dots and lines sway with a smooth divergence-free field
(the curl of a sum of travelling sine waves); light streaks ride the same field plus the local track direction. The walker's head
stirs it: a vortex around the head and a bulge that pushes the grid aside. Constant pace for now: steps are spread evenly over the film
("monotemporal"); the speed is one parameter, so the date gap between tiles can set it later.

The walker: its path as a thin line (moves over 300 km dotted), waits (the time offer) as small rings, the head as a ring. At each step
a small image of the tile appears: nir08 alone, in the one view's tone and stretch (wrs_wind_prep.py), redrawn as a line screen after
the Hugh Scott-Douglas series (fixed grey levels for every tile: dense hatch, light hatch, stipple, paper; outlines around the light
regions). Each image is carried by the wind, stays whole for a moment, then dissolves pixel by pixel (never turning grey). Its label
(only the newest three): lat lon, the tile's acquisition date, and n, the walker's novelty as
it weighs it: (w_glance z_glance + w_grid z_grid) / (w_glance + w_grid), in SD of its own running norms (learning progress left out).

Everything is grey on paper. Drawn at 2 x and reduced (antialiasing), piped to ffmpeg.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "data" / "landsat1" / "scenes.parquet"
FONT = "/System/Library/Fonts/Menlo.ttc"

# canvas (drawn at SS x the output size)
OUT_W, OUT_H, SS = 1920, 1080, 2
W, H = OUT_W * SS, OUT_H * SS
MARGIN_X = 60 * SS
KPX = (W - 2 * MARGIN_X) / 360.0  # px per degree
LAT_TOP = 85.0
Y_TOP = 115 * SS

PAPER, INK = 236, 16
G_DOT, G_DASH, G_STREAK, G_LABEL = 40, 60, 150, 90

ROWS_DESC = 125  # descending (day) rows of WRS-1


def proj(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    lon = (np.asarray(lon, float) + 180.0) % 360.0 - 180.0
    return MARGIN_X + (lon + 180.0) * KPX, Y_TOP + (LAT_TOP - np.asarray(lat, float)) * KPX


def mix(g: float, a: float) -> int:
    """Grey g at opacity a over paper."""
    return int(round(PAPER + (g - PAPER) * float(np.clip(a, 0.0, 1.0))))


# ---------------------------------------------------------------------------------------------------------------------------- grid
def wrs_grid() -> pd.DataFrame:
    s = pd.read_parquet(SCENES, columns=["path", "wrs_row", "centre_lat", "centre_lon", "night"])
    s = s[~s.night & (s.wrs_row <= ROWS_DESC)]
    g = s.groupby(["path", "wrs_row"]).agg(lat=("centre_lat", "median"), lon=("centre_lon", "median")).reset_index()
    g["x"], g["y"] = proj(g.lat, g.lon)
    return g


def polylines(g: pd.DataFrame, by: str, along: str, every: int = 5, max_gap: int = 3) -> list[tuple[int, np.ndarray, bool]]:
    """Indices into g of the dashed lines: every `every`-th value of `by`, ordered by `along`, broken at gaps and the dateline."""
    out = []
    for v, d in g[g[by] % every == 0].groupby(by):
        parts = []
        d = d.sort_values(along)
        idx, a, x = d.index.to_numpy(), d[along].to_numpy(), d.x.to_numpy()
        cut = np.flatnonzero((np.diff(a) > max_gap) | (np.abs(np.diff(x)) > W / 3)) + 1
        for part in np.split(idx, cut):
            if len(part) >= 3:
                parts.append(part)
        if parts:  # the longest piece carries the number
            parts.sort(key=len, reverse=True)
            out += [(int(v), q, j == 0) for j, q in enumerate(parts)]
    return out


def track_dirs(g: pd.DataFrame) -> np.ndarray:
    """Unit screen direction of the descending track at each centre (towards the next row of the same path)."""
    d = np.full((len(g), 2), np.nan)
    pos = g[["x", "y"]].to_numpy()
    for _, p in g.groupby("path"):
        p = p.sort_values("wrs_row")
        i, r = p.index.to_numpy(), p.wrs_row.to_numpy()
        for j in range(len(i)):
            k = j + 1 if j + 1 < len(i) and r[j + 1] - r[j] <= 3 else (j - 1 if j > 0 and r[j] - r[j - 1] <= 3 else None)
            if k is None:
                continue
            v = pos[i[max(j, k)]] - pos[i[min(j, k)]]
            if np.hypot(*v) < W / 3:
                d[i[j]] = v / (np.hypot(*v) + 1e-9)
    ok = np.isfinite(d[:, 0])
    t = cKDTree(pos[ok])
    _, nn = t.query(pos[~ok], k=1)
    d[~ok] = d[ok][nn]
    return d


# ---------------------------------------------------------------------------------------------------------------------------- wind
class Wind:
    """Divergence-free sway (curl of travelling sine waves) + the local descending track + the walker's vortex."""

    def __init__(self, g: pd.DataFrame, dirs: np.ndarray, seed: int = 7, track_speed: float = 34.0, curl_speed: float = 46.0,
                 sway_px: float = 6.0):
        r = np.random.default_rng(seed)
        n = 6
        lam = r.uniform(380, 1700, n) * SS / 2
        ang = r.uniform(0, 2 * np.pi, n)
        self.k = np.stack([np.cos(ang), np.sin(ang)], 1) * (2 * np.pi / lam)[:, None]
        self.w = r.uniform(0.15, 0.55, n) * r.choice([-1, 1], n)
        self.ph = r.uniform(0, 2 * np.pi, n)
        kk = np.hypot(*self.k.T)
        self.a = (curl_speed * SS / 2) / kk / np.sqrt(n)  # psi amplitude -> |v| ~ curl_speed
        self.sway = sway_px * SS / 2 / (curl_speed * SS / 2)  # displacement = sway * curl velocity (with a phase lag)
        self.track_speed = track_speed * SS / 2
        lx, ly = np.meshgrid(np.arange(0, W + 40, 40), np.arange(0, H + 40, 40))
        tree = cKDTree(g[["x", "y"]].to_numpy())
        dist, nn = tree.query(np.stack([lx.ravel(), ly.ravel()], 1), k=6)
        wgt = 1.0 / (dist + 20.0)
        v = (dirs[nn] * wgt[..., None]).sum(1)
        v /= np.hypot(*v.T)[:, None] + 1e-9
        self.lat = v.reshape(*lx.shape, 2)

    def curl(self, x: np.ndarray, y: np.ndarray, t: float, lag: float = 0.0) -> np.ndarray:
        arg = np.outer(x, self.k[:, 0]) + np.outer(y, self.k[:, 1]) + self.w * (t - lag) + self.ph
        c = np.cos(arg) * self.a
        return np.stack([(c * self.k[:, 1]).sum(1), -(c * self.k[:, 0]).sum(1)], 1)

    def track(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        i = np.clip(np.rint(y / 40).astype(int), 0, self.lat.shape[0] - 1)
        j = np.clip(np.rint(x / 40).astype(int), 0, self.lat.shape[1] - 1)
        return self.lat[i, j]

    def velocity(self, x, y, t, head, stir: float) -> np.ndarray:
        v = self.curl(x, y, t) + self.track(x, y) * self.track_speed
        if head is not None and stir > 0:
            dx, dy = x - head[0], y - head[1]
            r2 = dx * dx + dy * dy
            R = 220.0 * SS / 2
            s = stir * 2600.0 * SS / 2 / (r2 + (25 * SS / 2) ** 2) ** 0.5 * np.exp(-r2 / (2 * R * R))
            v += np.stack([-dy, dx], 1) / (np.sqrt(r2)[:, None] + 1e-6) * s[:, None]
        return v

    def displace(self, x, y, t, head, stir: float) -> np.ndarray:
        d = self.curl(x, y, t, lag=1.3) * self.sway
        if head is not None and stir > 0:
            dx, dy = x - head[0], y - head[1]
            r = np.hypot(dx, dy) + 1e-6
            R = 70.0 * SS / 2
            push = stir * 14.0 * SS / 2 * np.exp(-((r / R) ** 2))
            d += np.stack([dx / r * push, dy / r * push], 1)
        return d


# ---------------------------------------------------------------------------------------------------------------------------- tiles
def line_screen(grey: np.ndarray, px: int, seed: int) -> Image.Image:
    """nir08 grey [n, n] uint8 -> a px x px line-screen image (L): fixed levels, the same for every tile."""
    g = np.asarray(Image.fromarray(grey).resize((px, px), Image.Resampling.BOX), np.float32)
    g = gaussian_filter(g, 1.4)
    lv = np.digitize(g, (55, 100, 155))  # 0 darkest .. 3 paper
    yy, xx = np.mgrid[0:px, 0:px]
    diag = xx + yy
    rnd = np.random.default_rng(seed).random((px, px))
    ink = np.zeros((px, px), bool)
    ink |= (lv == 0) & (diag % 4 < 3)
    ink |= (lv == 1) & ((diag % 6 < 2) | (rnd < 0.08))
    ink |= (lv == 2) & ((diag % 12 < 1) & (rnd < 0.7) | (rnd < 0.05))
    light = lv == 3
    edge = np.zeros_like(light)
    edge[:, :-1] |= light[:, :-1] != light[:, 1:]
    edge[:-1, :] |= light[:-1, :] != light[1:, :]
    ink |= edge & ~light
    ink |= np.roll(ink & edge, 1, 1)  # outlines 2 px at 2 x
    ink[:2, :] = ink[-2:, :] = ink[:, :2] = ink[:, -2:] = True
    return Image.fromarray(np.where(ink, INK, PAPER).astype(np.uint8), "L")


# ---------------------------------------------------------------------------------------------------------------------------- film
def dashed(draw: ImageDraw.ImageDraw, pts: np.ndarray, phase: float, dash: float, gap: float, fill: int, width: int) -> None:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1:
        return
    q = np.arange(0, s[-1], 2.0)
    x, y = np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])
    on = ((q - phase) % (dash + gap)) < dash
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= 2:
            draw.line(list(zip(x[a:b], y[a:b])), fill=fill, width=width)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--outro", type=float, default=2.5, help="seconds after the last step")
    ap.add_argument("--img-px", type=int, default=44, help="image size in output px")
    ap.add_argument("--img-hold", type=float, default=0.6, help="s an image stays whole")
    ap.add_argument("--img-fade", type=float, default=2.0, help="s it then takes to dissolve")
    ap.add_argument("--drift", type=float, default=0.6, help="how strongly the wind carries the images (0: they stay put)")
    ap.add_argument("--streaks", type=int, default=2600)
    ap.add_argument("--stills", type=str, default=None, help="comma-separated frame numbers: write PNGs, no film")
    ap.add_argument("--name", type=str, default="wrs_wind")
    a = ap.parse_args()

    out = renders("wrs_wind", a.run)
    out.mkdir(exist_ok=True)
    st = pd.read_parquet(a.run / "steps.parquet").sort_values("step").reset_index(drop=True)
    stop = len(st) if a.stop is None else min(a.stop, len(st))
    st = st.iloc[a.start : stop].reset_index(drop=True)
    if (out / "greys.npz").exists():
        gz = np.load(out / "greys.npz")
        greys = dict(zip(gz["key"].tolist(), gz["grey"]))
    else:  # stand-in for sketching only: the viewer's CIR JPEGs, red channel = nir08 (chroma-subsampled)
        print("no greys.npz: stand-in from viewer/tiles JPEGs")
        greys = {int(p.stem): np.asarray(Image.open(p))[..., 0] for p in (a.run / "viewer" / "tiles").glob("*.jpg")}
    meta = (a.run / "config.yaml").read_text()
    cond = next((ln.split(":", 1)[1].strip() for ln in meta.splitlines() if ln.startswith("condition:")), "?")

    g = wrs_grid()
    dirs = track_dirs(g)
    wind = Wind(g, dirs)
    plines = polylines(g, "path", "wrs_row")
    rlines = polylines(g, "wrs_row", "path")
    gpos = g[["x", "y"]].to_numpy()

    sx, sy = proj(st.lat.to_numpy(), st.lon.to_numpy())
    spos = np.stack([sx, sy], 1)
    wg = st.get("w_glance", pd.Series(1.0, index=st.index)).fillna(1.0).to_numpy()
    wr = st.get("w_grid", pd.Series(1.0, index=st.index)).fillna(1.0).to_numpy()
    nov = (wg * st.z_glance.fillna(0).to_numpy() + wr * st.z_grid.fillna(0).to_numpy()) / (wg + wr)
    far = st.dist_km.fillna(0).to_numpy() > 300
    wait = (st.jump_type == "time").to_numpy()
    date = pd.to_datetime(st.tile_date).dt.strftime("%Y-%m-%d").to_numpy()
    clock = pd.to_datetime(st.clock).dt.strftime("%Y-%m-%d").to_numpy()
    lat, lon = st.lat.to_numpy(), st.lon.to_numpy()
    keys = st.image_key.astype(np.int64).to_numpy()

    fps, nst = a.fps, len(st)
    walk_s = a.seconds - a.outro
    nfr = int(round(a.seconds * fps))
    rate = nst / walk_s  # steps per second: constant (monotemporal)

    font = ImageFont.truetype(FONT, 9 * SS)
    font_hud = ImageFont.truetype(FONT, 11 * SS)
    font_num = ImageFont.truetype(FONT, 10 * SS)
    ipx = a.img_px * SS
    tiles: dict[int, Image.Image] = {}
    dissolve = np.random.default_rng(11).random((ipx, ipx))  # images fade by losing pixels, never by turning grey

    rng = np.random.default_rng(3)
    n_st = a.streaks
    TR = 10
    p = gpos[rng.integers(0, len(gpos), n_st)] + rng.normal(0, 6 * SS, (n_st, 2))
    trail = np.repeat(p[:, None, :], TR, 1)
    life = rng.uniform(1.5, 4.0, n_st)
    age = rng.uniform(0, 1, n_st) * life

    img_pos = np.zeros((nst, 2))
    img_born = np.full(nst, np.inf)

    stills = None if a.stills is None else {int(s) for s in a.stills.split(",")}
    ff = None
    if stills is None:
        mp4 = out / f"{a.name}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{OUT_W}x{OUT_H}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "slow",
                               "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    dt = 1.0 / fps
    last = max(stills) if stills else nfr - 1
    for f in range(last + 1):
        t = f * dt
        tau = min(t * rate, nst - 1e-6)  # continuous step position
        cur = int(tau)
        fr = tau - cur
        if cur + 1 < nst and not far[cur + 1]:
            head = spos[cur] + (spos[cur + 1] - spos[cur]) * fr
        else:
            head = spos[cur]
        stir = float(np.clip(1.0 - (t - walk_s) / a.outro, 0, 1)) if t > walk_s else 1.0
        born = (np.arange(nst) / rate <= t) & ~np.isfinite(img_born)
        for i in np.flatnonzero(born):
            img_born[i] = i / rate
            img_pos[i] = spos[i]

        # wind: streaks and images advance
        v = wind.velocity(trail[:, -1, 0], trail[:, -1, 1], t, head, stir)
        trail = np.roll(trail, -1, 1)
        trail[:, -1] = trail[:, -2] + v * dt
        age += dt
        dead = (age > life) | (trail[:, -1, 0] < MARGIN_X) | (trail[:, -1, 0] > W - MARGIN_X)
        if dead.any():
            k = int(dead.sum())
            npos = gpos[rng.integers(0, len(gpos), k)] + rng.normal(0, 6 * SS, (k, 2))
            trail[dead] = npos[:, None, :]
            age[dead] = 0.0
            life[dead] = rng.uniform(1.5, 4.0, k)
        alive = np.flatnonzero(np.isfinite(img_born) & (t - img_born < a.img_hold + a.img_fade))
        if a.drift > 0 and len(alive):
            img_pos[alive] += wind.velocity(img_pos[alive, 0], img_pos[alive, 1], t, head, stir) * dt * a.drift

        if stills is not None and f not in stills:
            continue

        im = Image.new("L", (W, H), PAPER)
        dr = ImageDraw.Draw(im)
        # streaks
        sa = np.clip(np.minimum(age / 0.5, (life - age) / 0.8), 0, 1)
        for j in range(n_st):
            if sa[j] > 0.05:
                pts = trail[j]
                if np.abs(np.diff(pts[:, 0])).max() < 50 * SS:
                    dr.line([tuple(q) for q in pts], fill=mix(G_STREAK, sa[j]), width=2 * SS)
        # grid: displaced dots and lines
        dpos = gpos + wind.displace(gpos[:, 0], gpos[:, 1], t, head, stir)
        for v_, idx, lab in plines:
            dashed(dr, dpos[idx], phase=wind.track_speed * t, dash=11 * SS, gap=8 * SS, fill=G_DASH, width=SS)
            if lab:
                e = dpos[idx[-1]]
                dr.text((e[0], e[1] + 9 * SS), str(v_), font=font_num, fill=G_LABEL, anchor="mt")
        for v_, idx, lab in rlines:
            dashed(dr, dpos[idx], phase=0.0, dash=11 * SS, gap=8 * SS, fill=G_DASH, width=SS)
            if lab:
                e = dpos[idx[-1]]
                dr.text((e[0] + 9 * SS, e[1]), str(v_), font=font_num, fill=G_LABEL, anchor="lm")
        rr = 1.25 * SS
        for x, y in dpos:
            dr.ellipse((x - rr, y - rr, x + rr, y + rr), fill=G_DOT)

        # the walker's path: grey by age, far moves dotted, waits as rings
        ages = (t - np.arange(cur + 1) / rate)
        for i in range(1, cur + 1):
            c = int(round(INK + (205 - INK) * (1 - np.exp(-ages[i] / 6.0))))
            p0, p1 = spos[i - 1], spos[i]
            if abs(p1[0] - p0[0]) > W / 2:
                continue
            if far[i]:
                dashed(dr, np.stack([p0, p1]), phase=0, dash=2 * SS, gap=4 * SS, fill=c, width=SS)
            else:
                dr.line([tuple(p0), tuple(p1)], fill=c, width=SS)
            if wait[i]:
                dr.ellipse((p1[0] - 5 * SS, p1[1] - 5 * SS, p1[0] + 5 * SS, p1[1] + 5 * SS), outline=c, width=SS)
        if cur + 1 < nst and not far[cur + 1]:
            dr.line([tuple(spos[cur]), tuple(head)], fill=INK, width=SS)

        # images, oldest first; labels newest first without overlap
        boxes = []
        for i in alive:
            aimg = float(np.clip(1.0 - (t - img_born[i] - a.img_hold) / a.img_fade, 0.0, 1.0))
            if aimg <= 0.0:
                continue
            k = int(keys[i])
            if k not in greys:
                continue
            if k not in tiles:
                tiles[k] = line_screen(greys[k], ipx, seed=k % 100003)
            x0, y0 = int(img_pos[i, 0] - ipx / 2), int(img_pos[i, 1] - ipx / 2)
            im.paste(tiles[k], (x0, y0), Image.fromarray(((dissolve < aimg) * 255).astype(np.uint8), "L"))
        for i in alive[::-1]:
            if len(boxes) >= 3:
                break
            al = 1.0 - (t - img_born[i]) / 1.0
            if al <= 0.05:
                continue
            x0, y0 = img_pos[i, 0] + ipx / 2 + 4 * SS, img_pos[i, 1] - ipx / 2
            txt = f"{abs(lat[i]):05.2f}{'N' if lat[i] >= 0 else 'S'} {abs(lon[i]):06.2f}{'E' if lon[i] >= 0 else 'W'}\n{date[i]}  n {nov[i]:+.2f}"
            bb = dr.multiline_textbbox((x0, y0), txt, font=font, spacing=2 * SS)
            if any(not (bb[2] < b[0] or bb[0] > b[2] or bb[3] < b[1] or bb[1] > b[3]) for b in boxes):
                continue
            boxes.append(bb)
            dr.rectangle((bb[0] - 2 * SS, bb[1] - 2 * SS, bb[2] + 2 * SS, bb[3] + 2 * SS), fill=PAPER)
            dr.multiline_text((x0, y0), txt, font=font, fill=INK if al > 0.5 else 110, spacing=2 * SS)

        # head
        hr = 7 * SS
        dr.ellipse((head[0] - hr, head[1] - hr, head[0] + hr, head[1] + hr), outline=INK, width=SS)
        dr.ellipse((head[0] - SS * 1.5, head[1] - SS * 1.5, head[0] + SS * 1.5, head[1] + SS * 1.5), fill=INK)

        # what this is, and the clock next to the step count
        yb = H - 52 * SS
        dr.text((MARGIN_X, yb), f"WRS-1  LANDSAT 1 MSS  1972-1978      walk {a.run.name}, {cond}, dry run (q = 1)",
                font=font_hud, fill=70)
        dr.text((MARGIN_X, yb + 18 * SS), f"step {a.start + cur:>5,} of {a.start + nst:,}      clock {clock[cur]}      "
                f"tile {date[cur]}", font=font_hud, fill=INK)
        dr.text((W - MARGIN_X, yb + 18 * SS), "nir08   path / row", font=font_hud, fill=70, anchor="ra")

        frame = im.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
        if stills is not None:
            frame.save(out / f"{a.name}_f{f:04d}.png")
            print("still", f)
        else:
            ff.stdin.write(frame.tobytes())
            if f % 60 == 0:
                print(f"frame {f}/{nfr}", flush=True)
    if ff is not None:
        ff.stdin.close()
        ff.wait()
        print("->", out / f"{a.name}.mp4")


if __name__ == "__main__":
    main()
