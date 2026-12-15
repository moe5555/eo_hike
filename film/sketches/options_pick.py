"""The eight compass offers around the current tile, and the pick: the view moves to the chosen offer. A sketch for the film.

    python film/sketches/options_pick.py runs/landsat1/dryrun/curious/w002 --steps 478-489

Per step: the offers fade in around the current tile, hold, then the pick. Compass pick, --motion camera (default): the view travels
to the chosen tile, one eased move and zoom carrying everything, until the chosen tile is the middle at the centre's size; the rest
fades as it is carried off. --motion glide: the chosen tile moves from its slot to the middle while the rest fades in place. Time pick (waiting for the next pass at the
same cell): the time offer is never shown; the new image fades into the middle in place while the offers fade.
Black background. Writes film/renders/options/<run>/pick_<motion>_<first>-<last>.mp4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.options_view import parse_steps  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)  # smootherstep


class Stage:
    def __init__(self, a, get) -> None:
        self.a, self.get = a, get
        self.W, self.H = a.size
        self.cache: dict[tuple[int, int], Image.Image] = {}

    def slot(self, k: int) -> tuple[float, float]:
        b = np.radians(45 * k)
        return self.W / 2 + self.a.rx * np.sin(b), self.H / 2 - self.a.ry * np.cos(b)

    def tile(self, key: int, s: int) -> Image.Image:
        if (key, s) not in self.cache:
            self.cache[(key, s)] = Image.fromarray(self.get(key)).resize((s, s), Image.Resampling.LANCZOS)
        return self.cache[(key, s)]

    def frame(self, items: list[tuple[int, float, float, float, float]]) -> np.ndarray:
        """items: (key, cx, cy, size, alpha), drawn in order (last on top), on black."""
        im = Image.new("RGB", (self.W, self.H))
        for key, cx, cy, s, al in items:
            if al <= 0.003:
                continue
            si = max(2, int(round(s)))
            im.paste(self.tile(key, si), (int(round(cx - si / 2)), int(round(cy - si / 2))), Image.new("L", (si, si), int(255 * al)))
        return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["478-489"])
    ap.add_argument("--motion", choices=["glide", "camera"], default="camera",
                    help="glide: the chosen tile moves to the middle; camera: the view travels to the chosen tile")
    ap.add_argument("--still", action="store_true", help="only a PNG of the first step's hold frame")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--here", type=int, default=340)
    ap.add_argument("--offer", type=int, default=200)
    ap.add_argument("--rx", type=int, default=620)
    ap.add_argument("--ry", type=int, default=380)
    ap.add_argument("--appear", type=float, default=0.5, help="s for the offers to fade in")
    ap.add_argument("--hold", type=float, default=1.2)
    ap.add_argument("--pick", type=float, default=1.0, help="s for the pick (glide or fade into the middle)")
    a = ap.parse_args()
    a.size = tuple(a.size)

    steps = parse_steps(a.steps)
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step")
    c = pd.read_parquet(a.run / "candidates.parquet", columns=["step", "kind", "bearing", "image_key", "chosen"], filters=[("step", "in", steps)])
    store = Landsat1ClockStore()
    st = Stage(a, store.get_lowres)
    W, H = a.size
    cx, cy = W / 2, H / 2
    if a.still:  # one hold frame of the first step, as PNG, for tuning the look
        o = c[c.step == steps[0]]
        here = int(s.loc[steps[0] - 1, "image_key"])
        items = [(here, cx, cy, a.here, 1.0)] + [(int(r.image_key), *st.slot(int(round(r.bearing / 45)) % 8), a.offer, 1.0)
                                                  for r in o[o.kind == "compass"].itertuples()]
        p = renders("options", a.run) / f"pick_still_{steps[0]}.png"
        Image.fromarray(st.frame(items)).save(p)
        print(p)
        return
    out = renders("options", a.run) / f"pick_{a.motion}_{steps[0]}-{steps[-1]}.mp4"
    w = Writer(out, a.size, a.fps, 18)
    n_app, n_hold, n_pick = (int(round(x * a.fps)) for x in (a.appear, a.hold, a.pick))
    here = int(s.loc[steps[0] - 1, "image_key"])
    for step in steps:
        o = c[c.step == step]
        ring = [(int(r.image_key), int(round(r.bearing / 45)) % 8) for r in o[o.kind == "compass"].itertuples()]
        ch = o[o.chosen].iloc[0]
        new = int(ch.image_key)
        for f in range(n_app + n_hold):
            al = ease(f / max(n_app, 1))
            items = [(here, cx, cy, a.here, 1.0)] + [(k, *st.slot(sl), a.offer, al) for k, sl in ring]
            w.put(st.frame(items))
        for f in range(n_pick):
            e = ease(f / max(n_pick - 1, 1))
            # the rest goes a little faster than the pick; with the camera it stays longer, so it is seen being carried off
            fade = 1 - ease(min(1.0, (1.0 if a.motion == "camera" else 1.6) * f / n_pick))
            if ch.kind == "time":
                items = [(k, *st.slot(sl), a.offer, fade) for k, sl in ring]
                items += [(here, cx, cy, a.here, 1.0), (new, cx, cy, a.here, e)]
            elif a.motion == "camera":
                # the view travels to the chosen tile: everything is carried by one move and zoom, focus from the middle to the slot
                sl = int(round(ch.bearing / 45)) % 8
                sx, sy = st.slot(sl)
                fx, fy, z = cx + (sx - cx) * e, cy + (sy - cy) * e, 1 + (a.here / a.offer - 1) * e
                cam = lambda x, y: (cx + z * (x - fx), cy + z * (y - fy))  # noqa: E731
                items = [(here, *cam(cx, cy), a.here * z, fade)]
                items += [(k, *cam(*st.slot(q)), a.offer * z, fade) for k, q in ring if q != sl]
                items += [(new, *cam(sx, sy), a.offer * z, 1.0)]
            else:
                sl = int(round(ch.bearing / 45)) % 8
                sx, sy = st.slot(sl)
                items = [(here, cx, cy, a.here * (1 - 0.08 * e), fade)]
                items += [(k, *st.slot(q), a.offer, fade) for k, q in ring if q != sl]
                items += [(new, sx + (cx - sx) * e, sy + (cy - sy) * e, a.offer + (a.here - a.offer) * e, 1.0)]
            w.put(st.frame(items))
        here = new
    w.put(st.frame([(here, cx, cy, a.here, 1.0)]), int(a.hold * a.fps))
    w.close()
    print(out)


if __name__ == "__main__":
    main()
