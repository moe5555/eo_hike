"""Quad pace: four walks side by side in a square (2 x 2), each tile held as long as the walker's drive holds it.

    python film/sketches/quad_pace.py                         # the four argmax walks of e19b -> film/renders/quad_pace/e19_argmax/quad_pace.mp4
    python film/sketches/quad_pace.py --runs runs/landsat1/e19_curious_s0 ... --tag e19_curious [--half]

Each quadrant shows one walk's tiles in walk order, in the one view, enlarged 4 x by nearest neighbour (at 2160 px), cut hard from
tile to tile. How long a tile stays on screen is the walker's own drive at that step (`drive_d`, the value the radius rule turns into
the angle of the next offers: a high drive keeps the offers close, a low one, boredom, widens them). So a tile that holds the walker
holds the screen, and a bored stretch flickers past. The four walks keep their own clocks; the quadrants change out of step, and a
walk that has used up its 1,000 steps fades and leaves its quadrant dark.

The mapping is common to the four walks: the drive's rank among all their steps, u in [0, 1], gives a hold of d_min * (d_max/d_min)^u
seconds (default 0.08-0.8 s: two to twenty frames at 25 fps). A walk that is bored more often is shorter on screen. The drive starts
only after the first 70 steps (drive_start; until then it is 0 and the angle is the smallest by rule): those steps have no pace of the
walker's own and are held at the middle of the range (u = 0.5), a steady beat that gives way to the walker's rhythm at step 71.

Display only. Set by hand: the drive as the pace, the rank mapping and its range, the layout, the hard cut. Emerged: the drive itself,
step by step, and so each walk's rhythm and length on screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import landsat1_embed as E  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.rhymes import FONT_MONO, font, fmt_ll  # noqa: E402

DEFAULT = [f"runs/landsat1/e19_argmax_s{i}" for i in range(4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=4, default=DEFAULT)
    ap.add_argument("--tag", default="e19_argmax")
    ap.add_argument("--d-min", type=float, default=0.08)
    ap.add_argument("--d-max", type=float, default=0.8)
    ap.add_argument("--fade", type=float, default=1.5, help="seconds a finished walk takes to go dark")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--half", action="store_true", help="1080 x 1080 preview")
    ap.add_argument("--steps", type=int, default=None, help="only the first n steps of each walk (a test)")
    a = ap.parse_args()

    walks = []
    for r in a.runs:
        run = Path(r) if Path(r).is_absolute() else ROOT / r
        s = pd.read_parquet(run / "steps.parquet").sort_values("step").reset_index(drop=True)
        if a.steps:
            s = s.iloc[: a.steps]
        meta = json.loads((run / "meta.json").read_text())
        walks.append((s, meta))

    # the pace: the drive's rank among all four walks' steps -> hold in frames
    def started(s: pd.DataFrame) -> np.ndarray:
        d = s.drive_d.to_numpy()
        return np.arange(len(d)) >= (np.flatnonzero(d != 0)[0] if (d != 0).any() else len(d))

    order = np.sort(np.concatenate([s.drive_d.to_numpy()[started(s)] for s, _ in walks]))
    holds = []
    for s, _ in walks:
        d, on = s.drive_d.to_numpy(), started(s)
        u = np.where(on, (np.searchsorted(order, d, "left") + np.searchsorted(order, d, "right")) / 2 / max(len(order), 1), 0.5)
        sec = a.d_min * (a.d_max / a.d_min) ** u
        cum = np.round(np.cumsum(sec) * a.fps).astype(int)  # frame at which each step ends (no drift from rounding)
        holds.append(np.diff(np.r_[0, cum]))
    for (s, m), h in zip(walks, holds):
        print(f"seed {m['seed']}: {len(s)} steps, {h.sum() / a.fps:.0f} s, median hold {np.median(h)} frames", flush=True)

    keys = sorted({int(k) for s, _ in walks for k in s.key})
    arrs, _, _ = E.store(8).get_many(keys, timeout=1800.0)
    print(f"tiles {len(arrs)}/{len(keys)}", flush=True)

    N = 1080 if a.half else 2160
    Q = N // 2
    T = 256 * 4 * N // 2160  # 4 x at 2160
    mx, my = (Q - T) // 2, int(14 * N / 2160)
    fm = font(FONT_MONO, int(21 * N / 2160))
    walker = {"softmax": "curious", "uniform": "Null", "argmax": "argmax"}

    def quadrant(s: pd.DataFrame, meta: dict, i: int) -> np.ndarray:
        im = Image.new("RGB", (Q, Q), (0, 0, 0))
        t = arrs.get(int(s.key.iloc[i]))
        if t is not None:
            im.paste(Image.fromarray(t).resize((T, T), Image.Resampling.NEAREST), (mx, my))
        d = ImageDraw.Draw(im)
        txt = (f"{walker.get(meta.get('choice', 'softmax'), '')} s{meta['seed']}   step {i + 1:>4}   {s.date.iloc[i]}   "
               f"{fmt_ll(s.lat.iloc[i], s.lon.iloc[i])}")
        d.text((mx, my + T + int(10 * N / 2160)), txt, fill=(150, 150, 150), font=fm)
        return np.asarray(im)

    out_dir = ROOT / "film" / "renders" / "quad_pace" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("quad_pace_half.mp4" if a.half else "quad_pace.mp4")
    w = Writer(out, (N, N), a.fps, a.crf)
    ends = [int(h.sum()) for h in holds]
    n_fade = int(a.fade * a.fps)
    total = max(ends) + n_fade + a.fps
    frame = np.zeros((N, N, 3), np.uint8)
    pos = [(q % 2 * Q, q // 2 * Q) for q in range(4)]
    cur = [-1] * 4
    bounds = [np.cumsum(h) for h in holds]
    last = [None] * 4
    for f in range(total):
        for q, ((s, meta), b) in enumerate(zip(walks, bounds)):
            x, y = pos[q]
            if f < ends[q]:
                i = int(np.searchsorted(b, f, side="right"))
                if i != cur[q]:
                    cur[q] = i
                    last[q] = quadrant(s, meta, i)
                    frame[y : y + Q, x : x + Q] = last[q]
            elif f < ends[q] + n_fade:
                g = 1 - (f - ends[q] + 1) / n_fade
                frame[y : y + Q, x : x + Q] = (last[q] * g).astype(np.uint8)
        w.put(frame)
        if f % (60 * a.fps) == 0:
            print(f"{f / a.fps:.0f} s of {total / a.fps:.0f}", flush=True)
    w.close()
    print(out)


if __name__ == "__main__":
    main()
