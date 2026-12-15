"""Novelty fade: each image of a walk fades in not uniformly but in the order its own novelty map gives (a sketch, not the film).

    python film/sketches/novelty_fade.py runs/landsat1/dryrun/curious/w002 --start 1000 --n 10            # both renderings
    python film/sketches/novelty_fade.py runs/landsat1/dryrun/curious/w002 --start 1000 --n 10 --map blocks

The map is the walker's own, read from the log, nothing recomputed: the grid eye's novelty of each of the 16 crops (4 x 4, 64 px)
of the chosen tile, at the step it chose it (crops.parquet, `n`, chosen rows). It is normalised within the tile (min 0, max 1), so
the most novel crop always arrives first and the least novel last; how novel the tile was as a whole does not set the pace.

A pixel starts to appear at onset (1 - m) * spread and ramps in over `ramp` seconds (smoothstep), m being the map at that pixel.
`--map soft` interpolates the 4 x 4 field (cubic, between crop centres, clamped at the edge); `--map blocks` keeps the crops as the
eye cut them. Interest, progress and glance novelty are tile-level and have no map; surprise (reconstruction error) has one but
carries no weight, so it is not used.

Two renderings (--mode, default both):
    black      fade in from black, hold, hard cut to black, a beat of black, the next image
    crossfade  the next image fades in over the last one, in its own novelty order

The image is the one view as the walker sees it (Landsat1ClockStore.get_lowres, 256 px CIR), enlarged by integer nearest
neighbour (x4 -> 1024 px). Writes film/renders/novelty_fade/<run>/: fade_<mode>_<map>_s<start>.mp4, maps_s<start>.png (each image beside its
map), timeline_s<start>.csv (the steps and their seconds in the film).
Set by hand here: the within-tile normalisation, the soft interpolation, spread, ramp, hold, black, the steps shown.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402

GRID = 4


def novelty_maps(run: Path, steps: list[int]) -> dict[int, np.ndarray]:
    c = pd.read_parquet(run / "crops.parquet", columns=["step", "crop", "n", "chosen"], filters=[("step", "in", steps)])
    c = c[c.chosen].sort_values(["step", "crop"])
    return {int(s): g.n.to_numpy(np.float64).reshape(GRID, GRID) for s, g in c.groupby("step")}


def normalise(n: np.ndarray) -> np.ndarray:
    lo, hi = n.min(), n.max()
    return np.full_like(n, 0.5) if hi - lo < 1e-12 else (n - lo) / (hi - lo)


def upsample(m: np.ndarray, px: int, kind: str) -> np.ndarray:
    if kind == "blocks":
        return np.kron(m, np.ones((px // GRID, px // GRID)))
    # pixel centre -> coordinate in crop units, crop centres at 0..GRID-1; mode nearest clamps beyond the outer centres
    u = (np.arange(px) + 0.5) / px * GRID - 0.5
    yy, xx = np.meshgrid(u, u, indexing="ij")
    return np.clip(map_coordinates(m, [yy, xx], order=3, mode="nearest"), 0.0, 1.0)


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Writer:
    def __init__(self, path: Path, px: int | tuple[int, int], fps: int, crf: int) -> None:
        w, h = (px, px) if isinstance(px, int) else px
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def put(self, f: np.ndarray, n: int = 1) -> None:
        b = np.ascontiguousarray(f, dtype=np.uint8).tobytes()
        for _ in range(n):
            self.p.stdin.write(b)

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


def render(out: Path, imgs: list[np.ndarray], masks: list[np.ndarray], mode: str, a) -> list[tuple[float, float]]:
    """Returns (fade start, hold end) in seconds per image."""
    fps, px = a.fps, imgs[0].shape[0]
    w = Writer(out, px, fps, a.crf)
    black = np.zeros_like(imgs[0], dtype=np.float32)
    n_fade = int(round((a.spread + a.ramp) * fps))
    times, f = [], 0
    w.put(black, int(a.black * fps))
    f += int(a.black * fps)
    prev = black
    for img, m in zip(imgs, masks):
        cur = img.astype(np.float32)
        onset = (1.0 - m)[..., None] * a.spread
        t0 = f / fps
        for i in range(n_fade):
            al = smoothstep((i / fps - onset) / a.ramp)
            w.put(prev * (1.0 - al) + cur * al)
        w.put(cur, int(a.hold * fps))
        f += n_fade + int(a.hold * fps)
        times.append((t0, f / fps))
        if mode == "black":
            w.put(black, int(a.black * fps))
            f += int(a.black * fps)
            prev = black
        else:
            prev = cur
    if mode == "crossfade":
        w.put(black, int(a.black * fps))
    w.close()
    return times


def sheet(path: Path, imgs: list[np.ndarray], masks: list[np.ndarray], raw: list[np.ndarray], steps: list[int], labels: list[str]) -> None:
    s, pad, lab = 256, 8, 16
    W = 2 * s + 3 * pad
    out = Image.new("RGB", (W * 2, (s + pad + lab) * ((len(imgs) + 1) // 2) + pad), (0, 0, 0))
    d = ImageDraw.Draw(out)
    for k, (im, m, n, st, lb) in enumerate(zip(imgs, masks, raw, steps, labels)):
        x0, y0 = (k % 2) * W + pad, (k // 2) * (s + pad + lab) + pad
        out.paste(Image.fromarray(im).resize((s, s), Image.Resampling.NEAREST), (x0, y0 + lab))
        out.paste(Image.fromarray((m * 255).astype(np.uint8)).resize((s, s), Image.Resampling.BILINEAR).convert("RGB"), (x0 + s + pad, y0 + lab))
        d.text((x0, y0), f"step {st}  {lb}  crop n {n.min():.2f}-{n.max():.2f}", fill=(200, 200, 200))
    out.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", choices=["black", "crossfade", "both"], default="both")
    ap.add_argument("--map", choices=["soft", "blocks"], default="soft")
    ap.add_argument("--scale", type=int, default=4, help="integer nearest-neighbour enlargement of the 256 px view")
    ap.add_argument("--spread", type=float, default=3.0, help="s between the most and the least novel pixel's onset")
    ap.add_argument("--ramp", type=float, default=1.2, help="s each pixel takes to appear")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--black", type=float, default=0.6)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()

    steps = list(range(a.start, a.start + a.n))
    st = pd.read_parquet(a.run / "steps.parquet").set_index("step").loc[steps]
    maps = novelty_maps(a.run, steps)
    store = Landsat1ClockStore()
    view = [store.get_lowres(int(k)) for k in st.image_key]
    px = view[0].shape[0] * a.scale
    imgs = [np.kron(v, np.ones((a.scale, a.scale, 1), np.uint8)) for v in view]
    norm = [normalise(maps[s]) for s in steps]
    masks = [upsample(m, px, a.map) for m in norm]

    out = renders("novelty_fade", a.run)
    out.mkdir(exist_ok=True)
    labels = [f"{r.grid_cell} {pd.Timestamp(r.tile_date):%Y-%m-%d} clock {pd.Timestamp(r.clock):%Y-%m-%d}" for r in st.itertuples()]
    sheet(out / f"maps_s{a.start}.png", view, [upsample(m, 256, a.map) for m in norm], [maps[s] for s in steps], steps, labels)
    rows = []
    for mode in (["black", "crossfade"] if a.mode == "both" else [a.mode]):
        p = out / f"fade_{mode}_{a.map}_s{a.start}.mp4"
        times = render(p, imgs, masks, mode, a)
        rows += [{"mode": mode, "step": s, "image_key": int(st.loc[s, "image_key"]), "grid_cell": st.loc[s, "grid_cell"], "label": lb,
                  "fade_start_s": t0, "hold_end_s": t1, "n_grid": float(st.loc[s, "n_grid"]), "I": float(st.loc[s, "I"]),
                  "crop_n": " ".join(f"{v:.3f}" for v in maps[s].ravel())} for s, lb, (t0, t1) in zip(steps, labels, times)]
        print(p)
    pd.DataFrame(rows).to_csv(out / f"timeline_s{a.start}.csv", index=False)
    print(out / f"maps_s{a.start}.png")


if __name__ == "__main__":
    main()
