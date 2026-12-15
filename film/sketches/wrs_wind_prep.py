"""Greys for the WRS wind film (film/sketches/wrs_wind.py): nir08 alone, per image of a clock-world walk.

    python film/sketches/wrs_wind_prep.py runs/landsat1/dryrun/curious/w002     # -> film/renders/wrs_wind/<run>/greys.npz

The grey is the nir08 channel of the one view (data/landsat1_store.render): TOA, sqrt tone, the fixed global stretch of nir08,
fill black. 178 x 178 native px, uint8. Kept beside the run so the film does not depend on the cache cap (missing tiles are
fetched from Planetary Computer again).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from film.sketches import renders  # noqa: E402
from data.landsat1_store import STRETCH_HI, STRETCH_LO, Landsat1ClockStore  # noqa: E402


def nir08_grey(toa: np.ndarray) -> np.ndarray:
    """TOA [4, n, n] -> uint8 [n, n]: render()'s nir08 channel, before its resize."""
    v = np.sqrt(np.maximum(toa[2].astype(np.float32), 0.0))
    g = np.clip((v - STRETCH_LO[0]) / (STRETCH_HI[0] - STRETCH_LO[0]), 0.0, 1.0) * 255.0
    return np.where(np.isfinite(g), g, 0.0).astype(np.uint8)


def main() -> None:
    run = Path(sys.argv[1])
    out = renders("wrs_wind", run)
    out.mkdir(exist_ok=True)
    keys = pd.read_parquet(run / "steps.parquet").image_key.astype(np.int64).unique()
    st = Landsat1ClockStore()
    failed = st.fetch_all(keys, desc="fetch")
    ok = [k for k in keys if k not in set(failed)]
    greys = np.stack([nir08_grey(st.bands(int(k))) for k in ok])
    np.savez_compressed(out / "greys.npz", key=np.asarray(ok, np.int64), grey=greys)
    print(f"{len(ok)} greys -> {out / 'greys.npz'}; failed {len(failed)}")


if __name__ == "__main__":
    main()
