"""Novelty crossfade with buzzing lines: novelty_fade.py's crossfade, with every image's scan lines humming (artefact_buzz.py, buzz).

    python film/sketches/fade_buzz.py runs/landsat1/dryrun/curious/w002 --start 1000 --n 5                          # plain, x4
    python film/sketches/fade_buzz.py runs/landsat1/dryrun/curious/w002 --start 1000 --n 5 --scale 3 --look bloom    # x3, bloom

Each image buzzes from the moment it starts to appear until it has dissolved under the next, with its own lines and its own noise.
Each frame blends the two buzzing images by the incoming image's novelty map (the grid eye's logged crop novelty, normalised within
the tile, soft). Writes film/renders/fade_buzz/<run>/crossfade_buzz_s<start>_n<n>[_x<scale>_<look>].mp4.

--look bloom (after the burnt, halated edges of Begotten): the image (256 px x scale, nearest neighbour) sits centred on a
--canvas px frame and, per frame:
    fuzz    the image softens toward the frame's edge (a blend with a blurred copy, weighted by a rounded-square edge ramp)
    glow    its own light, blurred wide, spills into the margin and lifts the edges (screen blend), flickering slowly
    bloom   highlights above --bloom_thr bleed into their surroundings everywhere
    grain   mono film grain (--grain, 0 = none) and a slight exposure flicker
All of it is display, applied after the image is made: the view itself is not changed.
Set by hand: everything novelty_fade.py and artefact_buzz.py set, that the two run together, and the whole look.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from film.sketches.artefact_buzz import Anim, enlarge  # noqa: E402
from film.sketches.novelty_fade import Writer, normalise, novelty_maps, smoothstep, upsample  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402


def blur(x: np.ndarray, sigma: float, down: int) -> np.ndarray:
    """Gaussian blur of float [H, W, 3] in 0-255, computed at 1/down size and enlarged bilinearly (fast for wide sigmas)."""
    H, W = x.shape[:2]
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if down > 1:
        im = im.resize((W // down, H // down), Image.Resampling.BOX)
    im = im.filter(ImageFilter.GaussianBlur(sigma / down))
    return np.asarray(im.resize((W, H), Image.Resampling.BILINEAR), np.float32)


class Bloom:
    def __init__(self, px: int, a, rng: np.random.Generator) -> None:
        self.c, self.px, self.a, self.rng = a.canvas, px, a, rng
        u = (np.arange(self.c) + 0.5) / self.c * 2 - 1
        yy, xx = np.meshgrid(u, u, indexing="ij")
        r = (np.abs(xx) ** 6 + np.abs(yy) ** 6) ** (1 / 6)  # rounded square: 0 at the centre, 1 at the frame's edge midpoints
        self.edge = smoothstep((r - a.edge_from) / (1.0 - a.edge_from))[..., None].astype(np.float32)
        self.flick = self.expo = 0.0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        a, c, p = self.a, self.c, self.px
        o = (c - p) // 2
        x = np.zeros((c, c, 3), np.float32)
        x[o:o + p, o:o + p] = img
        self.flick = 0.85 * self.flick + 0.15 * self.rng.normal(0, 1)
        self.expo = 0.7 * self.expo + 0.3 * self.rng.normal(0, 1)
        e = self.edge
        fuzzy = x * (1 - e) + blur(x, a.fuzz, 2) * e
        glow = blur(x, a.glow_sigma, 4) * a.glow * (1 + 0.25 * self.flick) * e
        bloom = blur(np.maximum(x - a.bloom_thr, 0) * (255 / (255 - a.bloom_thr)), a.bloom_sigma, 2) * a.bloom
        add = np.clip(glow + bloom, 0, 255) / 255
        out = 1 - (1 - fuzzy / 255) * (1 - add)  # screen
        out = out * (1 + 0.03 * self.expo)
        if a.grain > 0:
            out = out + self.rng.normal(0, a.grain / 255, (c, c, 1)).astype(np.float32)
        return np.clip(out * 255, 0, 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--scale", type=int, default=4, help="integer nearest-neighbour enlargement of the 256 px view")
    ap.add_argument("--spread", type=float, default=3.0)
    ap.add_argument("--ramp", type=float, default=1.2)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--black", type=float, default=0.6)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lo", type=float, default=10.0)
    ap.add_argument("--hi", type=float, default=28.0)
    ap.add_argument("--buzz_amp", type=float, default=0.6)
    ap.add_argument("--look", choices=["plain", "bloom"], default="plain")
    ap.add_argument("--canvas", type=int, default=1024, help="frame size with --look bloom")
    ap.add_argument("--edge_from", type=float, default=0.45, help="where the edge ramp starts (0 centre, 1 frame edge)")
    ap.add_argument("--fuzz", type=float, default=7.0, help="blur sigma at the edge, px")
    ap.add_argument("--glow", type=float, default=2.2)
    ap.add_argument("--glow_sigma", type=float, default=48.0)
    ap.add_argument("--bloom", type=float, default=0.55)
    ap.add_argument("--bloom_thr", type=float, default=150.0)
    ap.add_argument("--bloom_sigma", type=float, default=10.0)
    ap.add_argument("--grain", type=float, default=6.0)
    a = ap.parse_args()

    steps = list(range(a.start, a.start + a.n))
    st = pd.read_parquet(a.run / "steps.parquet").set_index("step").loc[steps]
    maps = novelty_maps(a.run, steps)
    store = Landsat1ClockStore()
    views = [store.get_lowres(int(k)) for k in st.image_key]
    px = views[0].shape[0] * a.scale
    masks = [upsample(normalise(maps[s]), px, "soft")[..., None] for s in steps]
    anims = [Anim(v, a, np.random.default_rng([a.seed, i])) for i, v in enumerate(views)]
    look = Bloom(px, a, np.random.default_rng([a.seed, 999])) if a.look == "bloom" else (lambda x: x)
    size = a.canvas if a.look == "bloom" else px

    out = renders("fade_buzz", a.run)
    out.mkdir(exist_ok=True)
    suffix = "" if (a.look == "plain" and a.scale == 4) else f"_x{a.scale}_{a.look}"
    path = out / f"crossfade_buzz_s{a.start}_n{a.n}{suffix}.mp4"
    w = Writer(path, size, a.fps, a.crf)
    black = np.zeros((px, px, 3), np.float32)
    n_black = int(a.black * a.fps)
    for _ in range(n_black):
        w.put(look(black))
    n_fade, n_hold = int(round((a.spread + a.ramp) * a.fps)), int(a.hold * a.fps)
    f, prev = 0, None
    for i, m in enumerate(masks):
        onset = (1.0 - m) * a.spread
        for j in range(n_fade + n_hold):
            t = f / a.fps
            cur = enlarge(anims[i].frame("buzz", t, a), a.scale).astype(np.float32)
            if j < n_fade:
                under = black if prev is None else enlarge(anims[prev].frame("buzz", t, a), a.scale).astype(np.float32)
                al = smoothstep((j / a.fps - onset) / a.ramp)
                cur = under * (1.0 - al) + cur * al
            w.put(look(cur))
            f += 1
        prev = i
    for _ in range(n_black):
        w.put(look(black))
    w.close()
    print(path)


if __name__ == "__main__":
    main()
