"""Experiment 19: what the walks took, as the walker saw it, beside a random draw of the pool (Moe: artistic results first).

    .venv/bin/python analysis/e19_embed/sheets.py [seed ...]   # -> runs/landsat1/e19_<walk>_s<seed>/taken.jpg (default seed 0),
                                                                #    runs/landsat1/e19_pool_random.jpg (if missing)

taken.jpg: the 1,000 tiles taken, in order, 25 per row, 64 px each (the one view, nothing repaired); a thin bar under each tile marks
the step's angle (black: alpha_min, grey to white: larger). pool_random.jpg: 1,000 pool tiles drawn at random (seed 0), the world's
own mix. Display only (Lanczos down to 64 px).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import landsat1_embed as E  # noqa: E402

RUNS = ROOT / "runs" / "landsat1"
TH, COLS, PAD, BAR, HEAD = 64, 25, 2, 4, 36


def sheet(st, keys: list[int], title: str, out: Path, shade: np.ndarray | None = None) -> None:
    arrs, dropped, _ = st.get_many(keys, timeout=600.0)
    rows = int(np.ceil(len(keys) / COLS))
    cell = TH + PAD + (BAR if shade is not None else 0)
    im = Image.new("RGB", (COLS * (TH + PAD) + PAD, HEAD + rows * cell + PAD), (14, 14, 14))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except OSError:
        f = ImageFont.load_default()
    d.text((PAD + 2, 9), title, fill=(225, 225, 225), font=f)
    for i, k in enumerate(keys):
        x, y = PAD + (i % COLS) * (TH + PAD), HEAD + (i // COLS) * cell
        if k in arrs:
            im.paste(Image.fromarray(arrs[k]).resize((TH, TH), Image.Resampling.LANCZOS), (x, y))
        if shade is not None:
            g = int(40 + 215 * shade[i])
            d.rectangle([x, y + TH, x + TH - 1, y + TH + BAR - 1], fill=(g, g, g) if shade[i] > 0 else (0, 0, 0))
    im.save(out, quality=90)
    print(out, len(keys), "dropped", len(dropped))


def main() -> None:
    st = E.store(8)
    seeds = [int(a) for a in sys.argv[1:]] or [0]
    for sd, n in [(sd, n) for sd in seeds for n in ("curious", "null", "argmax") if (RUNS / f"e19_{n}_s{sd}" / "steps.parquet").exists()]:
        s = pd.read_parquet(RUNS / f"e19_{n}_s{sd}" / "steps.parquet").sort_values("step")
        a = s.alpha_deg.to_numpy()
        shade = np.clip((a - a.min()) / max(a.max() - a.min(), 1e-9), 0, 1)
        sheet(st, [int(k) for k in s.key], f"e19 {n}, seed {sd}: the 1,000 tiles taken, in order (bar: the step's angle, black = alpha_min)",
              RUNS / f"e19_{n}_s{sd}" / "taken.jpg", shade)
    if (RUNS / "e19_pool_random.jpg").exists():
        return
    pool = pd.read_parquet(E.POOL_PQ)
    ok = np.isfinite(np.load(E.EMB, mmap_mode="r")[:, 0])
    pick = np.random.default_rng(0).choice(np.flatnonzero(ok), 1000, replace=False)
    sheet(st, [int(k) for k in pool.key.to_numpy()[pick]], "e19 pool: 1,000 tiles drawn at random (seed 0)", RUNS / "e19_pool_random.jpg")


if __name__ == "__main__":
    main()
