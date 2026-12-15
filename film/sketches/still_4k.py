"""A 4K still (3840 x 2160) of one Landsat 1 pass, north up, zoomed out only as far as a 16:9 frame needs to fit inside real data.

    python film/sketches/still_4k.py      # w002's step-1000 pass (path 150, rows 33-34, 1973-09-09) over path 149 row 33 (1973-09-08)

A Landsat 1 MSS scene is ~185 km (~3,080 px at 60 m) across track, so a 3,840 px wide frame does not fit in one pass at the
archive's own pixel size (the largest 16:9 frame inside path 150 rows 33-34 is 2,744 px wide). This reads whole scenes from Planetary
Computer, here two neighbouring passes a day apart; on one UTM zone their 60 m grids coincide, so they are joined by integer
offsets, nothing resampled. Where scenes overlap, the later one in --scenes is kept: the walk's pass on top, the seam where the date
changes left as it is. The one view: TOA reflectance from each scene's MTL, square-root tone, the fixed global
stretch (data/landsat1_store), CIR (nir08 / red / green), fill black. Then the largest north-up 16:9 rectangle that lies wholly in
the footprint (holes closed: isolated fill pixels inside stay black but do not cut the frame) (nearest to the key's cell among the largest), downsampled to 3840 x 2160 by area averaging (no detail invented; if
the rectangle is already >= 3840 px wide at 60 m, it is cut at 3840 px with no resampling at all). Nothing repaired: stripes, cloud
and saturation stay. Writes film/renders/stills/<name>_4k.png; the PNG's text chunk records scenes, crop and scale.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.landsat1_store import GDAL_ENV, STRETCH_HI, STRETCH_LO, TONE, Landsat1ClockStore, toa  # noqa: E402
from film.sketches import ROOT  # noqa: E402

W4, H4 = 3840, 2160


def read_scene(st: Landsat1ClockStore, sid: str) -> dict:
    import rasterio

    meta = st._scene_meta(sid)
    out = {}
    with rasterio.Env(**GDAL_ENV):
        for k in ("green", "red", "nir08", "qa_pixel"):
            with rasterio.open(st.sign(meta["href"][k])) as ds:
                out[k] = ds.read(1)
                out["transform"] = ds.transform
    out["meta"] = meta
    return out


def one_view(sc: dict, sun: float) -> np.ndarray:
    """Float CIR in 0-255 (NaN = fill), as data/landsat1_store.render before its resize."""
    m = sc["meta"]
    valid = (sc["qa_pixel"] & 1) == 0
    for b in ("green", "red", "nir08"):
        valid &= sc[b] > 0
    ch = np.stack([toa(sc[b], m["mult"][b], m["add"][b], sun) for b in ("nir08", "red", "green")], -1).astype(np.float32)
    if TONE == "sqrt":
        ch = np.sqrt(np.maximum(ch, 0.0))
    lo, hi = np.asarray(STRETCH_LO, np.float32), np.asarray(STRETCH_HI, np.float32)
    rgb = np.clip((ch - lo) / (hi - lo), 0.0, 1.0) * 255.0
    rgb[~valid] = np.nan
    return rgb


def largest_169(valid: np.ndarray, target: tuple[float, float], step: int = 8) -> tuple[int, int, int, int]:
    """(y, x, h, w) of the largest 16:9 rectangle wholly inside valid, searched on a step px lattice; among the largest, the one whose
    centre is nearest target (y, x)."""
    v = valid[: valid.shape[0] // step * step, : valid.shape[1] // step * step]
    small = v.reshape(v.shape[0] // step, step, v.shape[1] // step, step).all((1, 3))  # a coarse cell counts only if all valid
    bad = np.pad((~small).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    Hs, Ws = small.shape
    best = None
    lo_w, hi_w = 16, Ws
    while lo_w <= hi_w:  # binary search on width (in coarse cells); height = width * 9 / 16
        w = (lo_w + hi_w) // 2
        h = int(np.ceil(w * 9 / 16))
        if h > Hs:
            hi_w = w - 1
            continue
        s = bad[h:, w:] - bad[:-h, w:] - bad[h:, :-w] + bad[:-h, :-w]
        ys, xs = np.nonzero(s == 0)
        if len(ys):
            d = (ys + h / 2 - target[0] / step) ** 2 + (xs + w / 2 - target[1] / step) ** 2
            j = int(np.argmin(d))
            best = (int(ys[j]) * step, int(xs[j]) * step, h * step, w * step)
            lo_w = w + 1
        else:
            hi_w = w - 1
    assert best is not None, "no 16:9 rectangle fits"
    y, x, h, w = best
    return y, x, int(round(w * 9 / 16)), w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=int, default=15224249, help="an image key of the clock world: its scene's pass is rendered")
    ap.add_argument("--scenes", nargs="+", default=["LM01_L1TP_149033_19730908_02_T2", "LM01_L1TP_150033_19730909_02_T2",
                                                    "LM01_L1TP_150034_19730909_02_T2"],
                    help="scene ids on one UTM zone, in drawing order (later on top where they overlap)")
    ap.add_argument("--name", default="p149-150_19730908-09", help="file name stem")
    a = ap.parse_args()

    st = Landsat1ClockStore()
    sid, r0, c0, _ = st._resolve(a.key)
    scenes = pd.read_parquet(ROOT / "data" / "landsat1" / "scenes.parquet").set_index("id")
    pas = scenes.loc[a.scenes].reset_index()
    assert pas.epsg.nunique() == 1, "the scenes lie in different UTM zones: their grids do not coincide"
    assert sid in set(pas.id), f"the key's scene {sid} is not among the scenes"
    print(f"scenes: {', '.join(pas.id)}; cell window of key {a.key} in {sid} at r{r0} c{c0}")

    # the joined canvas, on the scenes' shared 60 m grid
    x_min, y_max = pas.x0.min(), pas.y0.max()
    x_max = max(r.x0 + r.width * 60 for r in pas.itertuples())
    y_min = min(r.y0 - r.height * 60 for r in pas.itertuples())
    Hc, Wc = int(round((y_max - y_min) / 60)), int(round((x_max - x_min) / 60))
    canvas = np.full((Hc, Wc, 3), np.nan, np.float32)
    for r in pas.itertuples():  # drawing order: a later scene overwrites the overlap
        sc = read_scene(st, r.id)
        assert abs(sc["transform"].a - 60) < 1e-6 and abs(sc["transform"].c - r.x0) < 1e-3 and abs(sc["transform"].f - r.y0) < 1e-3
        oy, ox = int(round((y_max - r.y0) / 60)), int(round((r.x0 - x_min) / 60))
        assert abs((y_max - r.y0) / 60 - oy) < 1e-6 and abs((r.x0 - x_min) / 60 - ox) < 1e-6, "grids do not coincide"
        rgb = one_view(sc, float(r.sun_elevation))
        h, w = rgb.shape[:2]
        tgt = canvas[oy:oy + h, ox:ox + w]
        ok = np.isfinite(rgb[..., 0])
        tgt[ok] = rgb[ok]
        if r.id == sid:
            target = (oy + r0 + 89, ox + c0 + 89)
    # framing: the footprint with its holes closed (the archive flags isolated pixels inside a scene as fill; they stay black in
    # the image, as stored, but do not cut the frame)
    footprint = binary_fill_holes(np.isfinite(canvas[..., 0]))
    y, x, h, w = largest_169(footprint, target)
    if w >= W4:  # a 3840 x 2160 window at 60 m fits: the one nearest the key's cell, no resampling at all
        step = 8
        v = footprint[: Hc // step * step, : Wc // step * step]
        small = v.reshape(v.shape[0] // step, step, v.shape[1] // step, step).all((1, 3))
        bad = np.pad((~small).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        hh, ww = H4 // step + 1, W4 // step
        sm = bad[hh:, ww:] - bad[:-hh, ww:] - bad[hh:, :-ww] + bad[:-hh, :-ww]
        ys, xs = np.nonzero(sm == 0)
        j = int(np.argmin((ys * step + H4 / 2 - target[0]) ** 2 + (xs * step + W4 / 2 - target[1]) ** 2))
        y, x, h, w = int(ys[j]) * step, int(xs[j]) * step, H4, W4
        img = Image.fromarray(np.nan_to_num(canvas[y:y + h, x:x + w]).round().astype(np.uint8))
        how, scale = "cut at the archive's 60 m pixels, no resampling", 1.0
    else:  # the data are narrower than 4K at 60 m: enlarged, for display only
        img = Image.fromarray(np.nan_to_num(canvas[y:y + h, x:x + w]).round().astype(np.uint8)).resize((W4, H4), Image.Resampling.LANCZOS)
        how, scale = "enlarged with Lanczos (display only)", w / W4
    km = (w * 0.06, h * 0.06)
    out = ROOT / "film" / "renders" / "stills" / f"{a.name}_4k.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("landsat1", f"scenes {', '.join(pas.id)} (drawing order); crop y{y} x{x} {w}x{h} px at 60 m ({km[0]:.0f} x {km[1]:.0f} km); "
                              f"{60 * scale:.1f} m per output px; {how}; one view (TOA, {TONE}, fixed stretch, CIR)")
    img.save(out, pnginfo=info)
    print(out)
    print(f"largest 16:9 in the footprint: {largest_169(footprint, target)[3]} px wide; frame {w} x {h} px at 60 m = {km[0]:.0f} x {km[1]:.0f} km; "
          f"{60 * scale:.1f} m per output px ({how})")


if __name__ == "__main__":
    main()
