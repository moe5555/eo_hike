"""The offers at each step, laid out: the current tile large in the middle, the eight compass offers evenly around it by bearing
(north up), the time offer smaller directly below the current tile. Black background, no marks. A sketch for the film.

    python film/sketches/options_view.py runs/landsat1/dryrun/curious/w002 --steps 40-49 --clip
    python film/sketches/options_view.py runs/landsat1/dryrun/curious/w002 --steps 1000 1001

The current tile is the tile the walker stands on when the offers are made (the previous step's choice; black at step 0).
Offers are the walker's own 256 px view. An offer that did not come (no later pass, a dropped fetch) leaves its slot black.
Writes film/renders/options/<run>/step_<s>.png, and with --clip options_<first>-<last>.mp4 (hard cut every --secs).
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
from data.landsat1_store import Landsat1ClockStore  # noqa: E402


def parse_steps(xs: list[str]) -> list[int]:
    out = []
    for x in xs:
        a, _, b = x.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def layout(a) -> dict:
    W, H = a.size
    cx, cy = W // 2, H // 2
    pos = {"here": (cx, cy, a.here), "time": (cx, cy + a.here // 2 + a.gap + a.time // 2, a.time)}
    for k in range(8):  # slot k = bearing k * 45 degrees, 0 = north, clockwise
        b = np.radians(45 * k)
        pos[k] = (int(round(cx + a.rx * np.sin(b))), int(round(cy - a.ry * np.cos(b))), a.offer)
    return pos


def frame(st: pd.Series, offers: pd.DataFrame, get, a) -> Image.Image:
    W, H = a.size
    im = Image.new("RGB", (W, H))
    pos = layout(a)
    tiles = {"here": st.here_key}
    for r in offers.itertuples():
        tiles["time" if r.kind == "time" else int(round(r.bearing / 45)) % 8] = r.image_key
    for slot, key in tiles.items():
        if key is None or slot not in pos:
            continue
        x, y, s = pos[slot]
        t = Image.fromarray(get(int(key))).resize((s, s), Image.Resampling.LANCZOS)
        im.paste(t, (x - s // 2, y - s // 2))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["40-49"])
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--secs", type=float, default=1.5)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--here", type=int, default=320, help="px of the current tile")
    ap.add_argument("--offer", type=int, default=192, help="px of a compass offer")
    ap.add_argument("--time", type=int, default=128, help="px of the time offer")
    ap.add_argument("--gap", type=int, default=16, help="px between the current tile and the time offer")
    ap.add_argument("--rx", type=int, default=620)
    ap.add_argument("--ry", type=int, default=416)
    a = ap.parse_args()
    a.size = tuple(a.size)

    steps = parse_steps(a.steps)
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step")
    c = pd.read_parquet(a.run / "candidates.parquet", columns=["step", "kind", "bearing", "image_key"], filters=[("step", "in", steps)])
    store = Landsat1ClockStore()
    out = renders("options", a.run)
    out.mkdir(exist_ok=True)
    w = Writer(out / f"options_{steps[0]}-{steps[-1]}.mp4", a.size, a.fps, 18) if a.clip else None
    for step in steps:
        here = s.loc[step - 1, "image_key"] if step > 0 else None  # step 0: the start tile is not in steps.parquet; left black
        im = frame(pd.Series({"here_key": here}), c[c.step == step], store.get_lowres, a)
        im.save(out / f"step_{step:04d}.png")
        if w is not None:
            w.put(np.asarray(im), int(a.secs * a.fps))
    if w is not None:
        w.close()
        print(out / f"options_{steps[0]}-{steps[-1]}.mp4")
    print(out)


if __name__ == "__main__":
    main()
