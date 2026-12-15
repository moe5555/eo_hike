"""The current tile clear in the middle; the eight offers only as horizontal lines that cover the whole canvas. A sketch for the film,
after the line panels of Sakamoto/Takatani's installation (inspiration/ryuichi-sakamoto-async-immersion-hamburger-bahnhof_xl.jpg).

    python film/sketches/options_lines.py runs/landsat1/dryrun/curious/w002 --steps 478-489
    python film/sketches/options_lines.py runs/landsat1/dryrun/curious/w002 --steps 482 --still

Each offer becomes lines: a narrow slit of it (column --slit, --smear px wide), each row drawn out across the canvas as one line,
the slit drifting --drift columns over the full width; the tile's 256 rows span the canvas height (crisp, ~4 px a row). Every canvas pixel mixes the eight offers' lines, weighted by its distance to each
offer's slot (w = (1 + d^2 / sigma^2)^(-p/2)), so the lines run everywhere and shade from one direction into the next. The current
tile sits on top, clear. Pick (camera): the view travels to the chosen slot, carrying the lines with it, the old centre fades as
it is carried off and the chosen offer resolves from its lines into the clear tile as it arrives. Time pick: the new tile fades in
place. The next step's lines cross-fade in. Writes film/renders/options/<run>/lines_<first>-<last>.mp4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.options_pick import ease  # noqa: E402
from film.sketches.options_view import parse_steps  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402


class Lines:
    def __init__(self, a, get) -> None:
        self.a, self.get = a, get
        self.W, self.H = a.size
        self.xx = np.arange(self.W, dtype=np.float32)
        self.yy = np.arange(self.H, dtype=np.float32)
        self.prof: dict[int, np.ndarray] = {}
        self.tiles: dict[tuple[int, int], Image.Image] = {}

    def slot(self, k: int) -> tuple[float, float]:
        b = np.radians(45 * k)
        return self.W / 2 + self.a.rx * np.sin(b), self.H / 2 - self.a.ry * np.cos(b)

    def lines_of(self, key: int) -> np.ndarray:
        if key not in self.prof:
            t = self.get(key).astype(np.float32)
            self.prof[key] = gaussian_filter1d(t, self.a.smear, axis=1, mode="nearest")
        return self.prof[key]

    def field(self, offers: list[tuple[int, float, float, float, float, float]]) -> np.ndarray:
        """offers: (key, x, y, slot x, slot y, zoom): where the offer is now, where its slot was, and the camera's zoom."""
        a, W, H = self.a, self.W, self.H
        num = np.zeros((H, W, 3), np.float32)
        den = np.zeros((H, W), np.float32)
        for key, x, y, ox, oy, z in offers:
            P = self.lines_of(key)
            n = P.shape[0]
            d2 = ((self.xx - x) ** 2)[None, :] + ((self.yy - y) ** 2)[:, None]
            w = (1 + d2 / (a.sigma * z) ** 2) ** (-a.sharp / 2)
            rows = np.clip(((self.yy - y) / z + oy) / H * n, 0, n - 1).astype(np.intp)
            # a slit: the tile's column a.slit, drifting a.drift columns across the whole canvas width, so each row is a line
            u = np.clip(a.slit + ((self.xx - x) / z + ox - W / 2) / W * a.drift, 0, n - 1.001)
            c0 = u.astype(np.intp)
            fr = (u - c0)[None, :, None]
            Pr = P[rows]
            num += w[..., None] * (Pr[:, c0] * (1 - fr) + Pr[:, c0 + 1] * fr)  # linear between columns: no steps along the line
            den += w
        return num / den[..., None] * a.gain

    def tile(self, key: int, s: int) -> Image.Image:
        if (key, s) not in self.tiles:
            self.tiles[(key, s)] = Image.fromarray(self.get(key)).resize((s, s), Image.Resampling.LANCZOS)
        return self.tiles[(key, s)]

    def compose(self, field: np.ndarray, tiles: list[tuple[int, float, float, float, float]]) -> np.ndarray:
        im = Image.fromarray(np.clip(field, 0, 255).astype(np.uint8))
        for key, cx, cy, s, al in tiles:
            if al <= 0.003:
                continue
            si = max(2, int(round(s)))
            im.paste(self.tile(key, si), (int(round(cx - si / 2)), int(round(cy - si / 2))), Image.new("L", (si, si), int(255 * al)))
        return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["478-489"])
    ap.add_argument("--still", action="store_true", help="only a PNG of the first step's hold frame")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--here", type=int, default=340)
    ap.add_argument("--offer", type=int, default=200, help="px a chosen offer has when it starts to resolve (sets the zoom)")
    ap.add_argument("--rx", type=int, default=620)
    ap.add_argument("--ry", type=int, default=380)
    ap.add_argument("--smear", type=float, default=2.0, help="tile px: the slit's width (Gaussian along the row)")
    ap.add_argument("--slit", type=float, default=128.0, help="tile column the lines are taken from")
    ap.add_argument("--drift", type=float, default=8.0, help="tile columns the slit moves across the full canvas width")
    ap.add_argument("--sigma", type=float, default=380.0, help="px: reach of an offer's lines")
    ap.add_argument("--sharp", type=float, default=8.0, help="how sharply the offers' regions part (higher = harder seams)")
    ap.add_argument("--gain", type=float, default=0.9, help="brightness of the lines")
    ap.add_argument("--appear", type=float, default=0.6, help="s for the next lines to cross-fade in")
    ap.add_argument("--hold", type=float, default=1.4)
    ap.add_argument("--pick", type=float, default=1.2)
    a = ap.parse_args()
    a.size = tuple(a.size)

    steps = parse_steps(a.steps)
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step")
    c = pd.read_parquet(a.run / "candidates.parquet", columns=["step", "kind", "bearing", "image_key", "chosen"], filters=[("step", "in", steps)])
    L = Lines(a, Landsat1ClockStore().get_lowres)
    W, H = a.size
    cx, cy = W / 2, H / 2

    def ring(step: int) -> list[tuple[int, int]]:
        o = c[(c.step == step) & (c.kind == "compass")]
        return [(int(r.image_key), int(round(r.bearing / 45)) % 8) for r in o.itertuples()]

    def at_rest(rg) -> list:
        return [(k, *L.slot(q), *L.slot(q), 1.0) for k, q in rg]

    out_dir = renders("options", a.run)
    if a.still:
        here = int(s.loc[steps[0] - 1, "image_key"])
        p = out_dir / f"lines_still_{steps[0]}.png"
        Image.fromarray(L.compose(L.field(at_rest(ring(steps[0]))), [(here, cx, cy, a.here, 1.0)])).save(p)
        print(p)
        return

    out = out_dir / f"lines_{steps[0]}-{steps[-1]}.mp4"
    w = Writer(out, a.size, a.fps, 18)
    n_app, n_hold, n_pick = (int(round(x * a.fps)) for x in (a.appear, a.hold, a.pick))
    here = int(s.loc[steps[0] - 1, "image_key"])
    prev_field = None  # the last frame's lines of the previous step, to cross-fade from
    zmax = a.here / a.offer
    for step in steps:
        rg = ring(step)
        ch = c[(c.step == step) & c.chosen].iloc[0]
        new = int(ch.image_key)
        rest = L.field(at_rest(rg))
        for f in range(n_app + n_hold):
            al = ease(f / max(n_app, 1))
            fld = rest if prev_field is None or al >= 1 else prev_field * (1 - al) + rest * al
            w.put(L.compose(fld, [(here, cx, cy, a.here, 1.0)]))
        if ch.kind == "time":  # waiting: the lines stay, the new tile fades in over the old one
            for f in range(n_pick):
                e = ease(f / max(n_pick - 1, 1))
                w.put(L.compose(rest, [(here, cx, cy, a.here, 1.0), (new, cx, cy, a.here, e)]))
            prev_field = rest
        else:
            sx, sy = L.slot(int(round(ch.bearing / 45)) % 8)
            for f in range(n_pick):
                e = ease(f / max(n_pick - 1, 1))
                fx, fy, z = cx + (sx - cx) * e, cy + (sy - cy) * e, 1 + (zmax - 1) * e
                cam = lambda x, y: (cx + z * (x - fx), cy + z * (y - fy))  # noqa: E731
                fld = L.field([(k, *cam(*L.slot(q)), *L.slot(q), z) for k, q in rg])
                tiles = [(here, *cam(cx, cy), a.here * z, 1 - e), (new, *cam(sx, sy), a.offer * z, ease(min(1.0, 1.4 * e)))]
                w.put(L.compose(fld, tiles))
            prev_field = fld
        here = new
    w.put(L.compose(prev_field, [(here, cx, cy, a.here, 1.0)]), int(a.hold * a.fps))
    w.close()
    print(out)


if __name__ == "__main__":
    main()
