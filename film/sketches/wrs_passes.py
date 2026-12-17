"""WRS passes: the passes a walk's tiles came from, drawn on the Landsat 1 Worldwide Reference System, the tiles on top. A still.

    python film/sketches/wrs_passes.py runs/landsat1/e17_world_curator_s0       # -> film/renders/wrs_passes/<run>/wrs_passes.png

The coordinates (as film/sketches/wrs_wind.py, after inspiration/Fig2.04_PathRowMap): plate carree. A dot at the centre of every WRS-1
path/row of the archive (day scenes, descending rows 1-125, median centre over the scenes); every fifth path and row a dashed line,
numbered at its end. Only places the archive holds are drawn.

A pass: every scene the archive holds of one orbit, i.e. the same path within 40 minutes of the tile's own scene (so a pass that
crosses midnight UTC stays whole; night passes included). Each scene is drawn as its nominal footprint on the swath: 185 km across
the track, 165 km along it, centred on the scene centre, turned to the local track (from the archive's median centres of the path's
neighbouring rows). Not the product's north-up box: that box holds fill around the image. Scenes of one pass are filled as one shape;
where passes overlap the grey darkens. Thin ticks mark the scene boundaries within a pass (where one product per date cuts it). The
scene that holds a tile is darker and outlined.

The tiles: the one view (CIR nir08 / red / green, sqrt tone, the fixed stretch, fill black) as the walker saw it, enlarged and pushed
apart so they do not overlap; a leader line runs to the cell (a dot: at this scale a ~10 km cell is a point). Under each: step, the
acquisition date, and the place the LLM named (e17 walks only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "data" / "landsat1" / "scenes.parquet"
FONT = "/System/Library/Fonts/Menlo.ttc"

PX_DEG = 22  # px per degree
MARGIN = 320  # room for tiles near the dateline
LAT_TOP, LAT_BOT = 84.0, -84.0
W = int(360 * PX_DEG + 2 * MARGIN)
H_MAP = int((LAT_TOP - LAT_BOT) * PX_DEG)
Y0 = 150
H = Y0 + H_MAP + 250

PAPER, INK = (236, 234, 228), (16, 16, 16)
G_DOT, G_DASH, G_LABEL = (150, 150, 146), (170, 170, 166), (110, 110, 106)

SWATH_KM, ALONG_KM, KM_DEG = 185.0, 165.0, 111.2
PASS_GAP = pd.Timedelta(minutes=40)


def proj(lat, lon):
    lon = np.asarray(lon, float)
    return MARGIN + (lon + 180.0) * PX_DEG, Y0 + (LAT_TOP - np.asarray(lat, float)) * PX_DEG


def offset(lat, lon, north_km, east_km):
    """Move (lat, lon) by km north and east (locally flat). lon is not wrapped, so a shape stays continuous across the dateline."""
    lat2 = lat + north_km / KM_DEG
    lon2 = lon + east_km / (KM_DEG * np.cos(np.radians(lat)))
    return lat2, lon2


# ------------------------------------------------------------------------------------------------------------------- the grid
def centres(sc: pd.DataFrame) -> pd.DataFrame:
    return sc.groupby(["path", "wrs_row"]).agg(lat=("centre_lat", "median"), lon=("centre_lon", "median")).reset_index()


def heading(c: pd.DataFrame, path: int, row: int, lat: float) -> np.ndarray:
    """Unit (north, east) of the track at path/row, increasing row, from the archive's median centres of neighbouring rows."""
    p = c[c.path == path].set_index("wrs_row")
    for a, b in ((row - 1, row + 1), (row, row + 1), (row - 1, row), (row - 2, row + 2), (row, row + 2), (row - 2, row)):
        if a in p.index and b in p.index:
            dn = (p.at[b, "lat"] - p.at[a, "lat"]) * KM_DEG
            dl = (p.at[b, "lon"] - p.at[a, "lon"] + 180) % 360 - 180
            de = dl * KM_DEG * np.cos(np.radians(lat))
            v = np.array([dn, de])
            return v / (np.hypot(*v) + 1e-9)
    return np.array([-1.0, 0.0])  # no neighbour: due south (descending)


def scene_quad(lat, lon, h):
    """Corners (lat, lon) of the nominal footprint: ALONG_KM along h, SWATH_KM across."""
    perp = np.array([-h[1], h[0]])
    out = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        v = h * a * ALONG_KM / 2 + perp * b * SWATH_KM / 2
        out.append(offset(lat, lon, v[0], v[1]))
    return np.array(out)


def poly_px(q):
    x, y = proj(q[:, 0], q[:, 1])
    return np.stack([x, y], 1)


def draw_wrapped(dr: ImageDraw.ImageDraw, pts: np.ndarray, fn) -> None:
    """Draw a shape and, if it pokes over the dateline, its copy 360 degrees over."""
    fn(dr, pts)
    span = 360 * PX_DEG
    if pts[:, 0].min() < MARGIN:
        fn(dr, pts + [span, 0])
    if pts[:, 0].max() > W - MARGIN:
        fn(dr, pts - [span, 0])


def dashed(dr, pts, dash=10.0, gap=7.0, fill=G_DASH, width=1):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1:
        return
    q = np.arange(0, s[-1], 1.5)
    x, y = np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])
    on = (q % (dash + gap)) < dash
    e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in zip(e[::2], e[1::2]):
        if b - a >= 2:
            dr.line(list(zip(x[a:b], y[a:b])), fill=fill, width=width)


def grid_lines(g: pd.DataFrame, by: str, along: str, every: int = 5, max_gap: int = 3):
    out = []
    for v, d in g[g[by] % every == 0].groupby(by):
        d = d.sort_values(along)
        a, lon = d[along].to_numpy(), d.lon.to_numpy()
        lat = d.lat.to_numpy()
        jump = np.hypot(np.diff(lat), (np.diff(lon) + 180) % 360 - 180) > 8  # a bad median centre must not draw a line across the map
        cut = np.flatnonzero((np.diff(a) > max_gap) | (np.abs(np.diff(lon)) > 90) | jump) + 1
        parts = sorted([p for p in np.split(np.arange(len(d)), cut) if len(p) >= 3], key=len, reverse=True)
        out += [(int(v), d.iloc[p], j == 0) for j, p in enumerate(parts)]
    return out


# ------------------------------------------------------------------------------------------------------------------- layout
def layout(anchors: np.ndarray, w: float, h: float, pad: float = 6.0, clear: float = 14.0, iters: int = 20000) -> np.ndarray:
    """Box centres near their anchors without overlap: push overlapping boxes apart along the smaller overlap, pull each to its anchor."""
    r = np.random.default_rng(0)
    p = anchors + np.array([0.0, -(h / 2 + clear + 2)]) + r.normal(0, 3, anchors.shape)  # start above the cell
    n = len(p)
    for it in range(iters):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
                ox, oy = w + pad - abs(dx), h + pad - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        s = np.sign(dx) if dx else r.choice([-1, 1])
                        p[i, 0] -= s * ox / 2
                        p[j, 0] += s * ox / 2
                    else:
                        s = np.sign(dy) if dy else r.choice([-1, 1])
                        p[i, 1] -= s * oy / 2
                        p[j, 1] += s * oy / 2
        for i in range(n if it < iters - 1500 else 0):  # no box covers a cell (anchors are obstacles), except in the last phase: overlap first
            dx, dy = anchors[:, 0] - p[i, 0], anchors[:, 1] - p[i, 1]
            ox, oy = w / 2 + clear - np.abs(dx), h / 2 + clear - np.abs(dy)
            for j in np.flatnonzero((ox > 0) & (oy > 0)):
                moved = True
                if ox[j] < oy[j]:
                    p[i, 0] -= (np.sign(dx[j]) or 1) * ox[j]
                else:
                    p[i, 1] -= (np.sign(dy[j]) or 1) * oy[j]
        if it < iters - 1500:  # the last iterations only separate, with no pull, so the final boxes do not overlap
            p += (anchors - p) * (0.02 if moved else 0.05)
        p[:, 0] = np.clip(p[:, 0], 12 + w / 2, W - 12 - w / 2)
        p[:, 1] = np.clip(p[:, 1], Y0 + h / 2, Y0 + H_MAP + 130 - h / 2)
        if not moved and it > 200:
            break
    print('layout: overlaps left' if moved else 'layout: no overlaps')
    return p


# ------------------------------------------------------------------------------------------------------------------- paint
NIGHT = (10, 12, 17)
PIGMENTS = [(200, 62, 46), (206, 152, 62), (52, 92, 172), (40, 132, 112), (192, 82, 112), (72, 152, 194), (226, 192, 72),
            (168, 88, 48), (108, 84, 164), (112, 142, 62), (226, 202, 142), (226, 92, 58)]  # cadmium red, ochre, cobalt, viridian,
# rose madder, cerulean, cadmium yellow, burnt sienna, violet, sap green, naples yellow, vermilion: identities, not data


def field(seed: int, shape, sigma) -> np.ndarray:
    """Smooth noise in [0, 1] (wrapping), anisotropic by sigma."""
    from scipy.ndimage import gaussian_filter

    f = gaussian_filter(np.random.default_rng(seed).random(shape).astype(np.float32), sigma, mode="wrap")
    z = (f - f.mean()) / (f.std() + 1e-9)
    return 0.5 + 0.5 * np.tanh(z)


def paint(canvas: np.ndarray, mask: Image.Image, quads: list[np.ndarray], c1, c2, seed: int, fields) -> None:
    """Lay one pass down as a brush stroke along its track: streaks along the track (bristles), dry-brush gaps, ragged sides and
    ends, a lighter ridge where the stroke thins. Stays inside its footprints, give or take the ragged edge."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    bb = mask.getbbox()
    if bb is None:
        return
    pad = 10
    x0, y0, x1, y1 = max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, W), min(bb[3] + pad, H)
    m = np.asarray(mask.crop((x0, y0, x1, y1)), np.float32)
    m_soft = gaussian_filter(m, 4.0)  # rounds the union of footprints: one stroke, not a stack of boxes
    yy, xx = np.nonzero(m_soft > 0.02)
    if not len(yy):
        return
    P = np.stack([xx + x0 + 0.5, yy + y0 + 0.5], 1)

    span = 360 * PX_DEG
    cs, inv, alen, wlen, sv = [], [], [], [], []
    acc = 0.0
    prev = None
    for q in quads:
        c = q.mean(0)
        if prev is not None:
            acc += np.hypot(*(c - prev))
        prev = c
        al, ac = q[1] - q[0], q[3] - q[0]
        for sh in (0.0, span, -span):  # the copies across the dateline
            cs.append(c + [sh, 0])
            inv.append(np.linalg.inv(np.stack([al, ac], 1)))  # oblique coordinates: the projection shears the footprint
            alen.append(np.hypot(*al))
            wlen.append(np.hypot(*ac))
            sv.append(acc)
    cs, inv, alen, wlen, sv = map(np.asarray, (cs, inv, alen, wlen, sv))
    _, k = cKDTree(cs).query(P)
    d = P - cs[k]
    ab = np.einsum("nij,nj->ni", inv[k], d)  # (along, across), each in [-0.5, 0.5] inside the footprint
    u = ab[:, 0] * alen[k] + sv[k]  # along the track, px, continuous over the pass
    v = ab[:, 1] * wlen[k] / 2.2  # across the track: a bristle is about 2 px wide, wherever the stroke is

    r = np.random.default_rng(seed)
    F, F2, F3 = fields
    ov, ou = r.integers(0, 10_000, 2)

    def samp(f, a, b):
        return f[(np.floor(a).astype(int) + ov) % f.shape[0], (np.floor(b).astype(int) + ou) % f.shape[1]]

    wob = 2.5 * (samp(F3, 0, u * 0.5) - 0.5)  # the hand wavers
    bristle = samp(F, v + wob, u)
    rough = samp(F2, v + wob, u)
    tone = samp(F3, v * 0.2, u * 0.3)
    edge = np.clip((m_soft[yy, xx] - 0.45) * 5.0 + 0.5 + (rough - 0.5) * 2.0, 0, 1)  # ragged, rounded rim
    dry = np.clip((bristle - 0.04) / 0.22, 0, 1)  # the brush runs dry in places: gaps along the bristles
    a = edge * dry * (0.58 + 0.40 * bristle)
    col = np.asarray(c1, np.float32) * (1 - 0.45 * tone[:, None]) + np.asarray(c2, np.float32) * (0.45 * tone[:, None])
    col = col * (0.74 + 0.46 * bristle[:, None])
    ridge = 4 * edge * (1 - edge)
    col = col + ridge[:, None] * 38.0
    Y, X = yy + y0, xx + x0
    canvas[Y, X] = canvas[Y, X] * (1 - a[:, None]) + col * a[:, None]


# ------------------------------------------------------------------------------------------------------------------- main
LOOKS = {
    "paper": dict(bg=PAPER, ink=INK, sub=G_LABEL, dot=G_DOT, dash=G_DASH, lab=G_LABEL, dot_r=1.4, dash_w=1, num_px=11,
                  tick=PAPER, outline=INK, frame=PAPER, frame_line=INK, lead=INK),
    "night": dict(bg=NIGHT, ink=(236, 234, 228), sub=(150, 150, 150), dot=(255, 255, 255, 200), dash=(255, 255, 255, 120),
                  lab=(255, 255, 255, 190), dot_r=2.0, dash_w=2, num_px=14, tick=NIGHT + (130,), outline=(255, 255, 255, 235),
                  frame=(16, 18, 24), frame_line=(200, 200, 200), lead=(230, 230, 226)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--img", type=int, default=132, help="tile size in px")
    ap.add_argument("--look", choices=list(LOOKS), default="paper",
                    help="paper: grey passes on paper; night: passes painted on a dark ground, white grid")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    T = LOOKS[a.look]
    name = a.name or ("wrs_passes" if a.look == "paper" else f"wrs_passes_{a.look}")

    out = renders("wrs_passes", a.run)
    st = pd.read_parquet(a.run / "steps.parquet").sort_values("step").reset_index(drop=True)
    meta = (a.run / "config.yaml").read_text()
    sc = pd.read_parquet(SCENES)
    sc["datetime"] = pd.to_datetime(sc.datetime)
    sid = sc.set_index("id")
    c_all = centres(sc)
    grid = centres(sc[~sc.night & (sc.wrs_row <= 125)])

    # the passes: same path, within 40 min of the tile's scene; in the order the walk first reached them
    tile_scene = sid.loc[st.q_scene]
    passes: dict[tuple, pd.DataFrame] = {}
    for r in tile_scene.itertuples():
        cand = sc[(sc.path == r.path) & ((sc.datetime - r.datetime).abs() <= PASS_GAP)]
        passes.setdefault((int(r.path), cand.datetime.min()), cand)
    visited = set(st.q_scene)
    n_scenes = sum(len(p) for p in passes.values())
    print(f"{len(st)} tiles, {len(visited)} scenes, {len(passes)} passes, {n_scenes} scenes in them")

    count = np.zeros((H, W), np.uint16)
    vis = Image.new("L", (W, H), 0)
    dv = ImageDraw.Draw(vis)
    ticks, outlines = [], []
    if a.look == "night":
        g = np.random.default_rng(1)
        base = np.ones((H, W, 3), np.float32) * np.array(T["bg"], np.float32)
        base += g.normal(0, 2.2, (H, W, 1)).astype(np.float32)  # a little grain in the ground
        fields = (field(21, (512, 4096), (0.7, 45)), field(22, (512, 4096), (3.0, 14)), field(23, (512, 4096), (8.0, 160)))
    for j, (key, p) in enumerate(passes.items()):
        m = Image.new("L", (W, H), 0)
        dm = ImageDraw.Draw(m)
        p = p.sort_values("wrs_row")
        quads = []
        for s_ in p.itertuples():
            h = heading(c_all, s_.path, s_.wrs_row, s_.centre_lat)
            q = poly_px(scene_quad(s_.centre_lat, s_.centre_lon, h))
            quads.append((s_, q))
            draw_wrapped(dm, q, lambda d, pts: d.polygon([tuple(x) for x in pts], fill=1))
            if s_.id in visited:
                draw_wrapped(dv, q, lambda d, pts: d.polygon([tuple(x) for x in pts], fill=255))
                outlines.append(q)
        for (s0, q0), (s1, q1) in zip(quads[:-1], quads[1:]):
            if s1.wrs_row - s0.wrs_row == 1:  # a boundary between neighbouring scenes: the cut across the track
                ticks.append(((q0[1] + q1[0]) / 2, (q0[2] + q1[3]) / 2))
        if a.look == "night":
            c1 = PIGMENTS[(j * 5) % len(PIGMENTS)]
            c2 = PIGMENTS[(j * 5 + 3) % len(PIGMENTS)]
            paint(base, m.point(lambda x: 255 * x), [q for _, q in quads], c1, c2, seed=100 + j, fields=fields)
        else:
            count += np.asarray(m, np.uint16)

    if a.look == "paper":
        base = np.ones((H, W, 3), np.float32) * np.array(PAPER, np.float32)
        tint = (0.62 ** np.minimum(count, 6).astype(np.float32))[..., None]  # each pass darkens by 38 %
        base = base * tint + np.array((92, 104, 120), np.float32) * (1 - tint)
        v = (np.asarray(vis, np.float32) / 255.0)[..., None] * 0.70
        base = base * (1 - v) + np.array((40, 46, 58), np.float32) * v
    im = Image.fromarray(base.clip(0, 255).astype(np.uint8), "RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    for t0, t1 in ticks:
        dr.line([tuple(t0), tuple(t1)], fill=T["tick"], width=1)
    font_num = ImageFont.truetype(FONT, T["num_px"])
    for val, d, lab in grid_lines(grid, "path", "wrs_row"):
        x, y = proj(d.lat, d.lon)
        dashed(dr, np.stack([x, y], 1), fill=T["dash"], width=T["dash_w"])
        if lab:
            dr.text((x[-1], y[-1] + 9), str(val), font=font_num, fill=T["lab"], anchor="mt")
    for val, d, lab in grid_lines(grid, "wrs_row", "path"):
        x, y = proj(d.lat, d.lon)
        dashed(dr, np.stack([x, y], 1), fill=T["dash"], width=T["dash_w"])
        if lab:
            dr.text((x[-1] + 9, y[-1]), str(val), font=font_num, fill=T["lab"], anchor="lm")
    gx, gy = proj(grid.lat, grid.lon)
    rr = T["dot_r"]
    for x, y in zip(gx, gy):
        dr.ellipse((x - rr, y - rr, x + rr, y + rr), fill=T["dot"])
    for q in outlines:
        draw_wrapped(dr, q, lambda d, pts: d.polygon([tuple(x) for x in pts], outline=T["outline"], width=1 if a.look == "paper" else 2))
    im = Image.alpha_composite(im, ov).convert("RGB")
    dr = ImageDraw.Draw(im)

    # tiles
    from data.landsat1_store import Landsat1TileStore

    store = Landsat1TileStore(workers=16, mem_low=200)
    S, LAB = a.img, 30
    ax, ay = proj(st.lat.to_numpy(), st.lon.to_numpy())
    anchors = np.stack([ax, ay], 1)
    box = layout(anchors, S + 6, S + 6 + LAB)
    font_lab = ImageFont.truetype(FONT, 11)
    for i, r in st.iterrows():  # leader lines first
        bx, by = box[i]
        ex = np.clip(anchors[i, 0], bx - S / 2, bx + S / 2)
        ey = np.clip(anchors[i, 1], by - (S + LAB) / 2, by + (S + LAB) / 2)
        dr.line([tuple(anchors[i]), (ex, ey)], fill=T["lead"], width=1)
    for i, r in st.iterrows():
        tile = Image.fromarray(store.get_lowres(int(r.tile_idx))).resize((S, S), Image.Resampling.LANCZOS)
        bx, by = box[i]
        x0, y0 = int(bx - S / 2), int(by - (S + LAB) / 2)
        dr.rectangle((x0 - 3, y0 - 3, x0 + S + 2, y0 + S + LAB + 1), fill=T["frame"], outline=T["frame_line"])
        im.paste(tile, (x0, y0))
        place = str(r.get("place", "") or "")
        dr.text((x0, y0 + S + 3), f"{int(r.step) + 1:>2}  {r.date}", font=font_lab, fill=T["ink"])
        dr.text((x0, y0 + S + 16), place[: S // 7], font=font_lab, fill=T["sub"])
    for x, y in anchors:
        dr.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=T["ink"])

    # what this is
    cond = "Null" if "null" in a.run.name else "curious"
    seed = next((ln.split(":", 1)[1].strip() for ln in meta.splitlines() if ln.startswith("seed:")), "?")
    f_t, f_s = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 14)
    how = ("each pass darkens the paper, so overlaps are darker" if a.look == "paper"
           else "each pass painted in its own colour (an identity, not data), in the order the walk reached it")
    dr.text((MARGIN, 40), f"WRS-1   LANDSAT 1 MSS   {a.run.name}  ({cond}, seed {seed}, {len(st)} steps)", font=f_t, fill=T["ink"])
    dr.text((MARGIN, 84), f"the {len(passes)} passes the {len(st)} tiles came from ({n_scenes} scenes the archive holds of them, swath 185 km; "
            f"{how}; the {len(visited)} scenes holding a tile outlined)   ·   the tiles in the one view (CIR nir08 / red / green)",
            font=f_s, fill=T["sub"])
    yb = Y0 + H_MAP + 150
    cut = "white ticks" if a.look == "paper" else "dark ticks"
    dr.text((MARGIN, yb), "dots: centres of the WRS-1 path/rows the archive holds (day, rows 1-125); dashed: every fifth path (numbered below) and row "
            "(numbered right)", font=f_s, fill=T["sub"])
    dr.text((MARGIN, yb + 24), "a pass: every scene of one orbit (same path within 40 min); footprints nominal (185 x 165 km, along the track); "
            f"{cut}: scene cuts within a pass", font=f_s, fill=T["sub"])
    dr.text((MARGIN, yb + 48), "under each tile: step, acquisition date, the place the LLM named   ·   plate carree, 22 px per degree",
            font=f_s, fill=T["sub"])
    im.save(out / f"{name}.png", optimize=True)
    im.resize((W // 3, H // 3), Image.Resampling.LANCZOS).save(out / f"{name}_small.jpg", quality=90)
    print("->", out / f"{name}.png", f"{W} x {H}")


if __name__ == "__main__":
    main()
