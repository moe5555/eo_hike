"""The 4K walk (film/sketches/walk_4k.py) with the offers: each step the walker's tile in its pass (the scene dimmed around it, 60 m,
nothing resampled), then its compass offers as bare tiles of the same size (178 px, each its own native window from its own scene,
no pass) on a ring at their true bearing (north up; the distance is not to scale). The unchosen offers fade, the view travels to the
chosen tile, and only then does the chosen tile's own pass fade in around it. A time pick (none in e14 100-149) is not shown as an
offer: the new tile and its pass fade in at the middle.

The offers of the tile at step k are the candidates logged at step k+1 (their chosen row is step k+1's tile). A step has 4-8 offers
when cells in range have no image; the gaps stay empty.

    python film/sketches/walk_4k_offers.py runs/landsat1/e14_l1_two_top4_mixed_s0 --steps 100-149

Writes film/renders/walk_4k/<run>/walk_4k_offers_s<first>-<last>.mp4.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.landsat1_store import Landsat1ClockStore, Landsat1TileStore, render  # noqa: E402
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.options_pick import ease  # noqa: E402
from film.sketches.options_view import parse_steps  # noqa: E402
from film.sketches.walk_4k import H4, N, W4, Scenes, frame  # noqa: E402


def put_tile(base: np.ndarray, tile: np.ndarray, cy: float, cx: float, alpha: float, edge: int) -> None:
    """Blend tile (N x N) onto base centred at screen (cy, cx), with a black edge of `edge` px around it; in place."""
    if alpha <= 0:
        return
    y0, x0 = int(round(cy - N / 2)), int(round(cx - N / 2))
    t = tile
    if edge:
        t = np.zeros((N + 2 * edge, N + 2 * edge, 3), np.uint8)
        t[edge:-edge, edge:-edge] = tile
        y0, x0 = y0 - edge, x0 - edge
    h, w = t.shape[:2]
    a, b, c, d = max(y0, 0), max(x0, 0), min(y0 + h, H4), min(x0 + w, W4)
    if c <= a or d <= b:
        return
    src = t[a - y0:c - y0, b - x0:d - x0].astype(np.float32)
    dst = base[a:c, b:d].astype(np.float32)
    base[a:c, b:d] = (dst + (src - dst) * alpha).round().astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["100-149"])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--radius", type=int, default=480, help="px from the tile's centre to an offer's centre")
    ap.add_argument("--edge", type=int, default=3, help="black edge around an offer, px")
    ap.add_argument("--dim", type=float, default=0.5, help="brightness of the pass around the walker's tile")
    ap.add_argument("--arrive", type=float, default=0.5, help="s on the tile in its pass before the offers")
    ap.add_argument("--offers_in", type=float, default=0.4)
    ap.add_argument("--look", type=float, default=0.9, help="s with all offers shown")
    ap.add_argument("--pick", type=float, default=0.35, help="s for the unchosen offers to fade")
    ap.add_argument("--move", type=float, default=0.8, help="s for the view to travel to the chosen tile")
    ap.add_argument("--pass_in", type=float, default=0.5, help="s for the chosen tile's pass to fade in")
    a = ap.parse_args()

    steps = parse_steps(a.steps)
    cfg = yaml.safe_load((a.run / "config.yaml").read_text())
    clock = bool(cfg.get("world_clock")) or (a.run / "walk.json").exists()
    st = Landsat1ClockStore() if clock else Landsat1TileStore()
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step")
    c = pd.read_parquet(a.run / "candidates.parquet", columns=["step", "kind", "bearing", "image_key", "chosen"],
                        filters=[("step", "in", steps[1:])])
    keys = sorted(set(int(k) for k in c.image_key))
    print(f"{len(keys)} offer tiles", flush=True)
    st.fetch_all(keys, desc="offers")
    tiles = {k: render(st.bands(k), out_px=N) for k in keys}  # the one view at 178 px: no resampling

    sc = Scenes(st)
    n = {k: int(round(getattr(a, k) * a.fps)) for k in ("arrive", "offers_in", "look", "pick", "move", "pass_in")}
    out = renders("walk_4k", a.run) / f"walk_4k_offers_s{steps[0]}-{steps[-1]}.mp4"
    w = Writer(out, (W4, H4), a.fps, a.crf)
    mid_y, mid_x = H4 / 2, W4 / 2

    def here(step: int):
        sid, r0, c0, sun = st._resolve(int(s.loc[step, "image_key"]))
        return sc(sid, float(sun)), r0, c0

    img, r0, c0 = here(steps[0])
    for i, step in enumerate(steps):
        cy, cx = r0 + N / 2, c0 + N / 2
        base = frame(img, cy, cx, (r0, c0), a.dim)
        w.put(base, n["arrive"])
        if i == len(steps) - 1:
            w.put(base, n["offers_in"] + n["look"])
            print(f"step {step} (last)", flush=True)
            break
        o = c[c.step == steps[i + 1]]
        ring = []
        for r in o[o.kind == "compass"].itertuples():
            b = math.radians(float(r.bearing))
            ring.append((int(r.image_key), a.radius * math.sin(b), -a.radius * math.cos(b), bool(r.chosen)))
        ch = o[o.chosen].iloc[0]
        new_img, nr0, nc0 = here(steps[i + 1])
        new_base = frame(new_img, nr0 + N / 2, nc0 + N / 2, (nr0, nc0), a.dim)

        def offers(alpha_un: float, alpha_ch: float, shift=(0.0, 0.0), on=None):
            f = base.copy() if on is None else on
            for k, dx, dy, chosen in ring:
                put_tile(f, tiles[k], mid_y + dy - shift[1], mid_x + dx - shift[0], alpha_ch if chosen else alpha_un, a.edge)
            return f

        for f in range(n["offers_in"]):
            e = ease((f + 1) / n["offers_in"])
            w.put(offers(e, e))
        w.put(offers(1, 1), n["look"])
        for f in range(n["pick"]):
            w.put(offers(1 - ease((f + 1) / n["pick"]), 1))
        if ch.kind == "compass":
            dx, dy = next((x, y) for k, x, y, chosen in ring if chosen)
            for f in range(n["move"]):  # the view travels; the pass and the current tile are carried, 1:1
                e = ease((f + 1) / n["move"])
                g = frame(img, cy + dy * e, cx + dx * e, (r0, c0), a.dim)
                w.put(offers(0, 1, (dx * e, dy * e), g))
            old = frame(img, cy + dy, cx + dx, (r0, c0), a.dim).astype(np.float32)
            for f in range(n["pass_in"]):  # the chosen tile's own pass fades in around it
                e = ease((f + 1) / n["pass_in"])
                g = (old + (new_base.astype(np.float32) - old) * e).round().astype(np.uint8)
                put_tile(g, tiles[int(ch.image_key)], mid_y, mid_x, 1.0, 0)
                w.put(g)
        else:  # time: the new tile and its pass fade in at the middle
            old = base.astype(np.float32)
            for f in range(n["move"] + n["pass_in"]):
                e = ease((f + 1) / (n["move"] + n["pass_in"]))
                w.put((old + (new_base.astype(np.float32) - old) * e).round().astype(np.uint8))
        img, r0, c0 = new_img, nr0, nc0
        print(f"step {step} -> {steps[i + 1]} ({len(ring)} offers, {ch.kind})", flush=True)
    w.close()
    print(out)


if __name__ == "__main__":
    main()
