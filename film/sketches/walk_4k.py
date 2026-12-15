"""A stretch of a walk in 4K at the archive's own pixels: each step a 3840 x 2160 window at 60 m (230 x 130 km) around the walker's
cell, cut from that cell's scene, nothing resampled. The tile the walker sees (its 178 px native window) at full brightness, the
rest of the scene dimmed. A step within the same scene pans 1:1 (integer shifts) from cell to cell; a step to another scene cuts.
Outside the scene's footprint is black: the scene as stored, its edges shown.

    python film/sketches/walk_4k.py runs/landsat1/e14_l1_two_top4_mixed_s0 --steps 100-149

Store: Landsat1ClockStore for clock-world walks (config `world_clock` or a walk.json), else Landsat1TileStore (the stack worlds of
e12-e15). Scenes are read whole from Planetary Computer, rendered in the one view (film/sketches/still_4k.one_view) and kept in
memory for consecutive steps. Writes film/renders/walk_4k/<run>/walk_4k_s<first>-<last>.mp4.
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.landsat1_store import Landsat1ClockStore, Landsat1TileStore  # noqa: E402
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.options_pick import ease  # noqa: E402
from film.sketches.options_view import parse_steps  # noqa: E402
from film.sketches.still_4k import one_view, read_scene  # noqa: E402

W4, H4 = 3840, 2160
N = 178  # the native window


class Scenes:
    def __init__(self, st, cap: int = 4) -> None:
        self.st, self.cap = st, cap
        self.mem: OrderedDict[str, np.ndarray] = OrderedDict()

    def __call__(self, sid: str, sun: float) -> np.ndarray:
        if sid not in self.mem:
            rgb = one_view(read_scene(self.st, sid), sun)
            self.mem[sid] = np.nan_to_num(rgb).round().astype(np.uint8)
            while len(self.mem) > self.cap:
                self.mem.popitem(last=False)
        self.mem.move_to_end(sid)
        return self.mem[sid]


def frame(img: np.ndarray, cy: float, cx: float, tile: tuple[int, int], dim: float) -> np.ndarray:
    """The 3840 x 2160 window of img centred (integer) on (cy, cx), black outside; outside the tile window dimmed."""
    H, W = img.shape[:2]
    y0, x0 = int(round(cy)) - H4 // 2, int(round(cx)) - W4 // 2
    out = np.zeros((H4, W4, 3), np.uint8)
    sy, sx = max(y0, 0), max(x0, 0)
    ey, ex = min(y0 + H4, H), min(x0 + W4, W)
    if ey > sy and ex > sx:
        out[sy - y0:ey - y0, sx - x0:ex - x0] = img[sy:ey, sx:ex]
    keep = out.copy()
    out = (out.astype(np.float32) * dim).astype(np.uint8)
    ty, tx = tile[0] - y0, tile[1] - x0  # the walker's tile, at full brightness
    a, b = max(ty, 0), max(tx, 0)
    c, d = min(ty + N, H4), min(tx + N, W4)
    if c > a and d > b:
        out[a:c, b:d] = keep[a:c, b:d]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["100-149"])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--pan", type=float, default=0.8, help="s to pan within a scene")
    ap.add_argument("--hold", type=float, default=0.8, help="s on each tile (after a pan; a cut holds pan + hold)")
    ap.add_argument("--dim", type=float, default=0.5, help="brightness of the scene around the walker's tile")
    a = ap.parse_args()

    steps = parse_steps(a.steps)
    cfg = yaml.safe_load((a.run / "config.yaml").read_text())
    clock = bool(cfg.get("world_clock")) or (a.run / "walk.json").exists()
    st = Landsat1ClockStore() if clock else Landsat1TileStore()
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step").loc[steps]
    sc = Scenes(st)
    out = renders("walk_4k", a.run) / f"walk_4k_s{steps[0]}-{steps[-1]}.mp4"
    w = Writer(out, (W4, H4), a.fps, a.crf)
    n_pan, n_hold = int(round(a.pan * a.fps)), int(round(a.hold * a.fps))
    prev = None  # (scene, centre y, centre x, tile)
    for step in steps:
        sid, r0, c0, sun = st._resolve(int(s.loc[step, "image_key"]))
        img = sc(sid, float(sun))
        cy, cx, tile = r0 + N / 2, c0 + N / 2, (r0, c0)
        if prev is not None and prev[0] == sid:  # pan at 1:1, the tile window gliding with the view
            for f in range(n_pan):
                e = ease(f / max(n_pan - 1, 1))
                py, px = prev[1] + (cy - prev[1]) * e, prev[2] + (cx - prev[2]) * e
                w.put(frame(img, py, px, (int(round(py - N / 2)), int(round(px - N / 2))), a.dim))
            w.put(frame(img, cy, cx, tile, a.dim), n_hold)
        else:  # another scene: a cut
            w.put(frame(img, cy, cx, tile, a.dim), n_pan + n_hold)
        prev = (sid, cy, cx, tile)
        print(f"step {step} {sid}", flush=True)
    w.close()
    print(out)


if __name__ == "__main__":
    main()
