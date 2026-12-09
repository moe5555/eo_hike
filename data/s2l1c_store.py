"""The nine-band world (notes/brief_nineband_build.md, D1.2): Major TOM Core-S2L1C in Dynamic World's nine bands, fetched lazily.

    from data.s2l1c_store import S2L1CStore
    store = S2L1CStore()                    # data/s2l1c/index.parquet; disk cache: config cache_dir, $EO_S2L1C_CACHE, or data/s2l1c/cache
    a = store.get_lowres(i)                 # uint8 [256, 256, 9]: the eyes' view (~41.7 m/px), DW-normalised x 255
    n = store.native(i)                     # uint8 [9, 1068, 1068]: native 10 m, the same array at full resolution (GAN crops)

    python data/s2l1c_store.py index                       # data/s2l1c/index.parquet from metadata.parquet (one product per cell)
    python data/s2l1c_store.py split --base 20000 --pool 20000   # reserve the base-GAN sample and the thread pool (seeded, nested)
    python data/s2l1c_store.py bench --n 64                # D1.2 measurements: bytes and seconds per tile, 429s
    python data/s2l1c_store.py footers                     # optional: cache every parquet footer (~0.94 MB each, 4,490 files)
    python data/s2l1c_store.py fetch --split pool          # pre-download the eyes' view of a split (the thread pool)
    python data/s2l1c_store.py pack --n 2000              # the pool's eye views in one array, for fast re-indexing
    python data/s2l1c_store.py roundtrip                   # Gate 1: the normalisation round trip on real tiles

The world (Moe 2026-12-08, 2026-12-09). Core-S2L1C as stored: one product per grid cell (the earliest, as the S2L2A world; 7,197 cells
hold two), nodata kept (a quirk, measured, never shown). The base-GAN sample and the thread pool are reserved by seed (`split`) and
taken out of the geographic world, so no walk can step onto a base tile.

The array (brief 1.3, D1.2). Bands B2, B3, B4, B5, B6, B7, B8, B11, B12 (Dynamic World's inputs, in its order). DN uint16; for
processing baseline >= 04.00 (read from the product id, N0400 = 04.00) 1000 DN is subtracted (the radiometric offset); values below
0 after the offset, and fill (DN 0), are clipped to 0 (set by hand; both shares are measured as quirks). The 20 m bands are upsampled
bilinearly to 10 m (as Dynamic World resamples to B2's projection). Then Dynamic World's normalisation, verbatim from
single_image_runner.ipynb (DW_REPO, DW_COMMIT): log(x * 0.005 + 1), (. - p30) / p70, exp(5 . - 1), . / (. + 1). Stored as uint8
round(255 s) (brief 1.3; Moe 2026-12-09: uint8 kept, the 1-DN gate is the float round trip, the uint8 step is measured and reported).
The eyes' view is the same normalised array box-averaged 1068 -> 256 px per band (the RGB world's BOX resize), then quantised.

Quirks (never shown to the walker), per tile and per 4 x 4 grid crop (native bounds round(k * 1068 / 4)): fill (DN 0 in any band),
neg (any band below the offset, fill excluded), sat (any band at 65535), cloud_mt (Major TOM's own 10 m cloud_mask column, > 0).

Remote reads: one ranged GET per tile, from the row group's first column to cloud_mask (~11 MB; the bands not needed in between are
~0.65 MB), served to pyarrow through the cached parquet footer. A footer is fetched once per file and cached on disk (cache/meta).
Signed CDN URLs are resolved once per file (re-resolved after 40 min or any error). An HTTP 429 pauses every thread of the store,
15 s doubling while they keep coming (cap 5 min); every fetch is timed and logged with its attempts and 429 count.

Disk cache (cache/<idx // 10000>/<idx>.npz, ~0.6 MB each): the eyes' view and the quirks. Recency is the mtime (touched on every
read); data/cache_cap.enforce(cap_gb, cache) evicts the oldest, never the files a running walk has pinned (cache/pins/*.txt).
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORLD = ROOT / "s2l1c"
META_PQ = WORLD / "metadata.parquet"
INDEX_PQ = WORLD / "index.parquet"
HF_REPO = "Major-TOM/Core-S2L1C"

BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12")  # Dynamic World's band order
BAND_NAMES = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12")
B20 = ("B05", "B06", "B07", "B11", "B12")  # 20 m in the archive (534 px), upsampled to 10 m
NATIVE_PX, LOW_PX, GRID = 1068, 256, 4
OFFSET_DN, OFFSET_FROM_BASELINE = 1000.0, 4.0
SAT_DN = 65535
# Human-facing composites (brief 1.3): channel indices into BANDS. Every figure names its composite.
COMPOSITES = {"432": (2, 1, 0), "843": (6, 2, 1), "1284": (8, 6, 2)}

# Dynamic World's normalisation, copied verbatim from single_image_runner.ipynb (cell "Define per-band constants") of
# github.com/google/dynamicworld at DW_COMMIT (cloned to third_party/dynamicworld). "These constants are 30/70 percentiles measured
# across a diverse set of surface conditions after a log transform."
DW_REPO = "https://github.com/google/dynamicworld"
DW_COMMIT = "0dd288fae5fb5291d988e5ea3c12eb91df481ec5"
NORM_PERCENTILES = np.array([
    [1.7417268007636313, 2.023298706048351],
    [1.7261204997060209, 2.038905204308012],
    [1.6798346251414997, 2.179592821212937],
    [1.7734969472909623, 2.2890068333026603],
    [2.289154079164943, 2.6171674549378166],
    [2.382939712192371, 2.773418590375327],
    [2.3828939530384052, 2.7578332604178284],
    [2.1952484264967844, 2.789092484314204],
    [1.554812948247501, 2.4140534947492487]])
QUIRKS = ("fill", "neg", "sat", "cloud_mt")


# -- the array ---------------------------------------------------------------------------------------------------------------
def baseline_of(product_id) -> np.ndarray:
    """Processing baseline from the product id: S2A_MSIL1C_..._N0400_... -> 4.00."""
    s = pd.Series(np.atleast_1d(product_id)).str.extract(r"_N(\d{4})_")[0].astype(float) / 100.0
    return s.to_numpy()


def _p(x: np.ndarray, band_axis: int, band: int | None):
    if band is not None:  # one band: scalar constants
        return NORM_PERCENTILES[band, 0], NORM_PERCENTILES[band, 1]
    sh = [1] * x.ndim
    sh[band_axis] = len(BANDS)
    return NORM_PERCENTILES[:, 0].reshape(sh), NORM_PERCENTILES[:, 1].reshape(sh)


def dw_normalise(x: np.ndarray, band_axis: int = 0, band: int | None = None) -> np.ndarray:
    """Reflectance DN (offset already removed) -> Dynamic World's (0, 1) space. Verbatim arithmetic of the notebook.
    band: x holds that one band only."""
    p0, p1 = _p(x, band_axis, band)
    y = np.log(x * 0.005 + 1)
    y = (y - p0) / p1
    y = np.exp(y * 5 - 1)
    return y / (y + 1)


def dw_denormalise(s: np.ndarray, band_axis: int = 0, band: int | None = None) -> np.ndarray:
    """The inverse of dw_normalise: (0, 1) -> DN (offset removed). Used by the round-trip gate and by readouts in DN."""
    p0, p1 = _p(np.asarray(s), band_axis, band)
    s = np.clip(np.asarray(s, np.float64), 1e-7, 1 - 1e-7)
    y = np.log(s / (1 - s))
    y = (y + 1) / 5 * p1 + p0
    return (np.exp(y) - 1) / 0.005


def to_u8(s: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def _resize(a: np.ndarray, px: int, how: str) -> np.ndarray:
    """One float32 band resized with PIL ('F' mode): bilinear (upsampling, pixel centres aligned) or box (area average)."""
    from PIL import Image

    m = Image.Resampling.BILINEAR if how == "bilinear" else Image.Resampling.BOX
    return np.asarray(Image.fromarray(a.astype(np.float32, copy=False), "F").resize((px, px), m), dtype=np.float32)


def crop_bounds(n: int = NATIVE_PX, k: int = GRID) -> np.ndarray:
    return np.rint(np.arange(k + 1) * n / k).astype(int)


def process(dn: dict[str, np.ndarray], baseline: float, cloud: np.ndarray | None = None) -> dict:
    """Raw DN bands (uint16; 10 m at 1068 px, 20 m at 534 px) -> the normalised float32 stack [9, 1068, 1068], the eyes' view
    uint8 [256, 256, 9] and the quirks (tile [Q], crops [16, Q])."""
    off = OFFSET_DN if baseline >= OFFSET_FROM_BASELINE else 0.0
    full = np.empty((len(BANDS), NATIVE_PX, NATIVE_PX), np.float32)
    fill = np.zeros((NATIVE_PX, NATIVE_PX), bool)
    neg = np.zeros_like(fill)
    sat = np.zeros_like(fill)
    for b, name in enumerate(BANDS):
        a = dn[name]
        if a.shape[0] != NATIVE_PX:  # 20 m: quirk masks on the native grid by nearest (each 20 m pixel covers 2 x 2)
            f0, s0 = a == 0, a >= SAT_DN
            n0 = (a < off) & ~f0
            fill |= f0.repeat(2, 0).repeat(2, 1)
            sat |= s0.repeat(2, 0).repeat(2, 1)
            neg |= n0.repeat(2, 0).repeat(2, 1)
            x = _resize(np.maximum(a.astype(np.float32) - off, 0.0), NATIVE_PX, "bilinear")
        else:
            fill |= a == 0
            sat |= a >= SAT_DN
            neg |= (a < off) & (a != 0)
            x = np.maximum(a.astype(np.float32) - off, 0.0)
        full[b] = x
    full = dw_normalise(full).astype(np.float32)
    eye = np.stack([_resize(full[b], LOW_PX, "box") for b in range(len(BANDS))], -1)
    cl = (cloud > 0) if cloud is not None else np.zeros_like(fill)
    masks = (fill, neg & ~fill, sat, cl)
    cb = crop_bounds()
    q_crop = np.array([[m[cb[r]:cb[r + 1], cb[c]:cb[c + 1]].mean() for m in masks] for r in range(GRID) for c in range(GRID)], np.float32)
    q_tile = np.array([m.mean() for m in masks], np.float32)
    return {"full": full, "eye": to_u8(eye), "q_tile": q_tile, "q_crop": q_crop, "offset": off}


def decode_tif(b: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(b) as mf, mf.open() as ds:
        return ds.read(1)


# -- the index ---------------------------------------------------------------------------------------------------------------
def build_index() -> pd.DataFrame:
    if not META_PQ.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(HF_REPO, "metadata.parquet", repo_type="dataset", local_dir=WORLD)
    m = pd.read_parquet(META_PQ)
    n_all = len(m)
    m = m.sort_values(["grid_cell", "timestamp"]).drop_duplicates("grid_cell", keep="first")
    m = m.sort_values(["centre_lat", "centre_lon"], ascending=[False, True]).reset_index(drop=True)
    idx = pd.DataFrame({
        "idx": np.arange(len(m), dtype=np.int64),
        "grid_cell": m.grid_cell.to_numpy(),
        "lat": m.centre_lat.to_numpy(),
        "lon": m.centre_lon.to_numpy(),
        "timestamp": pd.to_datetime(m.timestamp, format="%Y%m%dT%H%M%S").to_numpy(),
        "cloud_cover": m.cloud_cover.to_numpy(),
        "nodata": m.nodata.to_numpy(),
        "product_id": m.product_id.to_numpy(),
        "baseline": baseline_of(m.product_id.to_numpy()),
        "crs": m.crs.to_numpy(),
        "parquet_url": m.parquet_url.to_numpy(),
        "parquet_row": m.parquet_row.to_numpy().astype(np.int32),
    })
    sys.path.insert(0, str(ROOT))
    from global_index import cover_class  # noqa: E402

    idx["cover"] = cover_class(idx.lat.to_numpy(), idx.lon.to_numpy())
    idx["split"] = "world"
    idx.attrs.update(n_metadata_rows=n_all)
    print(f"[s2l1c] metadata rows {n_all} -> one per cell {len(idx)}; baseline >= 4.00: {(idx.baseline >= 4).mean():.1%}")
    return idx


def reserve(idx: pd.DataFrame, n_base: int, n_pool: int, seed: int) -> pd.DataFrame:
    """Draw the base-GAN sample and the thread pool, disjoint, uniformly over the world (seeded). Both leave the geographic world.
    Nested by construction: one seeded permutation; the base is taken from its front, the pool from its back (pool_rank 0 = the
    last tile of the permutation). So a larger base or pool, drawn later with the same seed, contains the smaller one, and the first
    pool tiles (the thread start list) lie in every pool. Each tile's place in the permutation is kept (perm_rank)."""
    assert n_base + n_pool <= len(idx)
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(idx))
    sp = np.full(len(idx), "world", dtype=object)
    sp[pick[:n_base]] = "base"
    sp[pick[len(idx) - n_pool :]] = "pool"
    perm_rank = np.empty(len(idx), np.int64)
    perm_rank[pick] = np.arange(len(idx))
    pool_rank = np.full(len(idx), -1, np.int64)
    pool_rank[pick[::-1][:n_pool]] = np.arange(n_pool)
    idx = idx.assign(split=sp, perm_rank=perm_rank, pool_rank=pool_rank)
    idx.attrs.update(split_seed=seed, n_base=n_base, n_pool=n_pool)
    return idx


def start_lists(idx: pd.DataFrame, seed: int, n: int = 100) -> dict[str, pd.DataFrame]:
    """The ordered start lists shared by curious and Null (Charter): geo, world tiles in a seeded order; thread, the first pool
    tiles in pool order (in every pool size). Uniform over the archive: ocean and coast included, as stored."""
    rng = np.random.default_rng([seed, 1])
    w = np.flatnonzero(idx.split.to_numpy() == "world")
    geo = rng.choice(w, n, replace=False)
    pr = idx.pool_rank.to_numpy()
    thr = np.argsort(np.where(pr >= 0, pr, np.iinfo(np.int64).max))[:n]
    cols = ["idx", "grid_cell", "lat", "lon", "cover", "timestamp"]
    return {"geo": idx.loc[geo, cols].reset_index(drop=True), "thread": idx.loc[thr, cols].reset_index(drop=True)}


def load_index() -> pd.DataFrame:
    return pd.read_parquet(INDEX_PQ)


def cache_root(cfg: dict | None = None) -> Path:
    c = (cfg or {}).get("cache_dir") or os.environ.get("EO_S2L1C_CACHE")
    return Path(c) if c else WORLD / "cache"


# -- remote ------------------------------------------------------------------------------------------------------------------
class _Span(io.RawIOBase):
    """A read-only file of `size` bytes whose bytes [lo, lo + len(buf)) are in memory: pyarrow reads one row group's column chunks
    from it without touching the network. Reads outside the span raise (they would mean a footer that doesn't match the span)."""

    def __init__(self, buf: bytes, lo: int, size: int) -> None:
        self.buf, self.lo, self.size, self.pos = buf, lo, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        a = self.pos - self.lo
        if a < 0 or a + n > len(self.buf):
            raise IOError(f"read [{self.pos}, {self.pos + n}) outside the fetched span [{self.lo}, {self.lo + len(self.buf)})")
        b[:n] = self.buf[a : a + n]
        self.pos += n
        return n


class S2L1CStore:
    """Same interface as data/tile_store.TileStore for agent/walk9.py: get_many, get_lowres, prefetch, cached, summary, fetch_log."""

    def __init__(self, cache_dir: Path | str | None = None, workers: int = 8, retries: int = 8, mem_low: int = 4000,
                 index: pd.DataFrame | None = None, footer_mem: int = 64) -> None:
        self.idx = index if index is not None else load_index()
        self.N = len(self.idx)
        self.url = self.idx.parquet_url.to_numpy()
        self.row = self.idx.parquet_row.to_numpy()
        self.cell = self.idx.grid_cell.to_numpy()
        self.pid = self.idx.product_id.to_numpy()
        self.base = self.idx.baseline.to_numpy()
        self.lat, self.lon = self.idx.lat.to_numpy(), self.idx.lon.to_numpy()
        self.cache = Path(cache_dir) if cache_dir is not None else cache_root()
        for d in ("meta", "pins"):
            (self.cache / d).mkdir(parents=True, exist_ok=True)
        self.retries = retries
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="s2l1c")
        self.lock = threading.Lock()
        self.inflight: dict[tuple, Future] = {}
        self.meta_locks: dict[str, threading.Lock] = {}
        self.meta_mem: OrderedDict[str, tuple] = OrderedDict()
        self.footer_mem = footer_mem
        self.mem: OrderedDict[int, np.ndarray] = OrderedDict()
        self.qmem: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.mem_cap = mem_low
        self.stats = {"hit_mem": 0, "hit_disk": 0, "remote": 0, "fail": 0, "retry": 0, "rate_limited": 0, "remote_sec": 0.0,
                      "remote_bytes": 0, "footer_fetch": 0, "footer_sec": 0.0, "process_sec": 0.0}
        self.cool_until, self.n429, self.last429 = 0.0, 0, 0.0
        self.signed: dict[str, tuple[str, float]] = {}
        self.fetch_log: list[tuple] = []  # (idx, seconds, attempts, bytes, n429, process_sec)
        self.events429: list[tuple[float, float]] = []  # (time, pause seconds)

    # -- paths -----------------------------------------------------------------------------------------------------------
    def cache_path(self, i: int) -> str:
        """Path of tile i's cache file relative to the cache (what pins list; data/cache_cap.py)."""
        return f"{int(i) // 10000}/{int(i)}.npz"

    def _p(self, i: int) -> Path:
        return self.cache / self.cache_path(i)

    def cached(self, i: int) -> bool:
        return int(i) in self.mem or self._p(i).exists()

    def _touch(self, p: Path) -> None:
        try:
            os.utime(p)
        except OSError:
            pass

    # -- remote ----------------------------------------------------------------------------------------------------------
    def _signed(self, url: str, refresh: bool = False) -> str:
        """Resolve a Hub file URL once to its signed CDN location; range reads there don't count towards the Hub's resolver limit."""
        import requests

        with self.lock:
            e = self.signed.get(url)
        if e is not None and not refresh and time.time() - e[1] < 2400:
            return e[0]
        from huggingface_hub import get_token

        tok = get_token()
        r = requests.head(url, allow_redirects=False, timeout=30, headers={"Authorization": f"Bearer {tok}"} if tok else {})
        if r.status_code == 429:
            raise RuntimeError(f"429 resolver rate limit (Retry-After {r.headers.get('Retry-After')})")
        if r.status_code not in (200, 301, 302, 303, 307, 308):
            raise RuntimeError(f"resolve {url}: HTTP {r.status_code}")
        loc = r.headers.get("Location", url) if r.is_redirect else url
        if loc.startswith("/"):
            loc = "https://huggingface.co" + loc
        with self.lock:
            self.signed[url] = (loc, time.time())
        return loc

    def _get(self, url: str, lo: int, hi: int) -> bytes:
        import requests

        r = requests.get(self._signed(url), headers={"Range": f"bytes={lo}-{hi - 1}"}, timeout=120)
        if r.status_code == 429:
            raise RuntimeError(f"429 rate limit (Retry-After {r.headers.get('Retry-After')})")
        if r.status_code in (401, 403):
            with self.lock:
                self.signed.pop(url, None)
            raise RuntimeError(f"HTTP {r.status_code}: signed URL expired")
        if r.status_code != 206 or len(r.content) != hi - lo:
            raise RuntimeError(f"range [{lo}, {hi}) of {url}: HTTP {r.status_code}, {len(r.content)} bytes")
        return r.content

    def _footer(self, url: str):
        """(FileMetaData, file size) of one parquet file: from memory, from cache/meta, or fetched (the file's tail)."""
        import pyarrow.parquet as pq

        with self.lock:
            if url in self.meta_mem:
                self.meta_mem.move_to_end(url)
                return self.meta_mem[url]
            lk = self.meta_locks.setdefault(url, threading.Lock())
        with lk:
            with self.lock:
                if url in self.meta_mem:
                    return self.meta_mem[url]
            name = url.rsplit("/", 1)[-1].replace(".parquet", "")
            mp, jp = self.cache / "meta" / f"{name}.meta", self.cache / "meta" / f"{name}.json"
            if mp.exists() and jp.exists():
                md, size = pq.read_metadata(mp), json.loads(jp.read_text())["size"]
            else:
                import requests

                t0 = time.time()
                h = requests.head(self._signed(url), timeout=30)
                size = int(h.headers["Content-Length"])
                tail = self._get(url, size - 8, size)
                flen = int.from_bytes(tail[:4], "little")
                assert tail[4:] == b"PAR1", f"{url}: not a parquet file"
                buf = self._get(url, size - 8 - flen, size)
                md = pq.ParquetFile(_Span(buf, size - 8 - flen, size)).metadata
                tmp = f"{mp}.part{os.getpid()}_{threading.get_ident()}"
                md.write_metadata_file(tmp)
                try:
                    os.replace(tmp, mp)
                    jp.write_text(json.dumps({"size": size}))
                except OSError:  # Windows: another walker has the footer open; its copy is identical
                    Path(tmp).unlink(missing_ok=True)
                with self.lock:
                    self.stats["footer_fetch"] += 1
                    self.stats["footer_sec"] += time.time() - t0
            with self.lock:
                self.meta_mem[url] = (md, size)
                while len(self.meta_mem) > self.footer_mem:
                    self.meta_mem.popitem(last=False)
            return md, size

    def _span(self, md, r: int, cols) -> tuple[int, int]:
        rg = md.row_group(r)
        names = [rg.column(c).path_in_schema for c in range(rg.num_columns)]
        span = []
        for n in cols:
            cc = rg.column(names.index(n))
            st = cc.dictionary_page_offset if cc.has_dictionary_page and cc.dictionary_page_offset else cc.data_page_offset
            span.append((st, st + cc.total_compressed_size))
        return min(s for s, _ in span), max(e for _, e in span)

    def _fix_path(self, i: int) -> Path:
        return self.cache / "meta" / "rowfix" / f"{int(i)}.json"

    def baseline(self, i: int) -> float:
        """The processing baseline of the product tile i's row actually holds (the index's, unless a fetch found otherwise)."""
        f = self._fix_path(i)
        return float(json.loads(f.read_text())["baseline_stored"]) if f.exists() else float(self.base[i])

    def _read_remote(self, i: int) -> tuple[dict, np.ndarray, int, float]:
        """One ranged GET for tile i's row group, from its first column to cloud_mask. -> (DN bands, cloud mask, bytes, baseline).
        An archive quirk (found 2026-12-09, cell 256D_1267L): the metadata can name a product that the row does not hold (there, the
        cell's other product, stored twice). The row's grid cell must be tile i's; its product is taken as stored, with that
        product's baseline for the offset, and the discrepancy is recorded in cache/meta/rowfix/<i>.json (a readout, not a repair)."""
        import pyarrow.parquet as pq

        url, r = self.url[i], int(self.row[i])
        md, size = self._footer(url)
        need = ("product_id", "grid_cell") + BANDS + ("cloud_mask",)
        lo, hi = self._span(md, r, need)
        buf = self._get(url, lo, hi)
        tb = pq.ParquetFile(_Span(buf, lo, size), metadata=md).read_row_group(r, columns=list(need))
        cell, pid = tb.column("grid_cell")[0].as_py(), tb.column("product_id")[0].as_py()
        if cell != self.cell[i]:
            raise RuntimeError(f"row mismatch for tile {i}: cell {self.cell[i]} vs {cell} in row {r} of {url}")
        base = float(self.base[i])
        if pid != self.pid[i]:
            base = float(baseline_of(pid)[0])
            d = self.cache / "meta" / "rowfix"
            d.mkdir(parents=True, exist_ok=True)
            self._fix_path(i).write_text(json.dumps({"idx": int(i), "grid_cell": cell, "url": url, "row": r, "product_meta": self.pid[i],
                                                     "product_stored": pid, "baseline_meta": float(self.base[i]), "baseline_stored": base}))
            with self.lock:
                self.stats["product_mismatch"] = self.stats.get("product_mismatch", 0) + 1
        dn = {b: decode_tif(tb.column(b)[0].as_py()) for b in BANDS}
        return dn, decode_tif(tb.column("cloud_mask")[0].as_py()), len(buf), base

    def _fetch(self, i: int) -> tuple[dict, np.ndarray]:
        t0, err, n429 = time.time(), None, 0
        for a in range(self.retries):
            w = self.cool_until - time.time()
            if w > 0:  # the whole store is backing off after a 429
                time.sleep(w)
            try:
                dn, cloud, nb, base = self._read_remote(i)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = e
                with self.lock:
                    self.stats["retry"] += 1
                if "429" in str(e):
                    n429 += 1
                    with self.lock:
                        self.stats["rate_limited"] += 1
                        self.n429 = self.n429 + 1 if time.time() - self.last429 < 300 else 1
                        self.last429 = time.time()
                        pause = min(15.0 * 2 ** (self.n429 - 1), 300.0)
                        self.cool_until = max(self.cool_until, time.time() + pause)
                        self.events429.append((time.time(), pause))
                else:
                    time.sleep(min(2.0**a, 30.0) * (1 + 0.25 * np.random.rand()))
        dt = time.time() - t0
        if err is not None:
            with self.lock:
                self.stats["fail"] += 1
                self.fetch_log.append((i, dt, a + 1, 0, n429, 0.0))
            raise err
        with self.lock:
            self.stats["remote"] += 1
            self.stats["remote_sec"] += dt
            self.stats["remote_bytes"] += nb
        return dn, cloud, (dt, a + 1, nb, n429, base)

    def _load(self, i: int) -> np.ndarray:
        """Tile i into the disk cache (eyes' view + quirks); returns the eyes' view."""
        p = self._p(i)
        if p.exists():
            try:
                with np.load(p) as z:
                    eye, qt, qc = z["eye"], z["q_tile"], z["q_crop"]
                with self.lock:
                    self.stats["hit_disk"] += 1
                self._touch(p)
                self.qmem[i] = (qt, qc)
                return eye
            except Exception:  # noqa: BLE001  a half-written or truncated file (a killed process): fetch again
                p.unlink(missing_ok=True)
        dn, cloud, (dt, att, nb, n429, base) = self._fetch(i)
        t1 = time.time()
        out = process(dn, base, cloud)
        pt = time.time() - t1
        with self.lock:
            self.stats["process_sec"] += pt
            self.fetch_log.append((i, dt, att, nb, n429, pt))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.part{os.getpid()}_{threading.get_ident()}.npz")
        np.savez(tmp, eye=out["eye"], q_tile=out["q_tile"], q_crop=out["q_crop"])
        try:
            os.replace(tmp, p)
        except OSError:  # Windows: another walker holds the file open; its copy is identical
            tmp.unlink(missing_ok=True)
        self.qmem[i] = (out["q_tile"], out["q_crop"])
        return out["eye"]

    def _submit(self, i: int) -> Future:
        with self.lock:
            fut = self.inflight.get(("eye", i))
            if fut is None:
                fut = self.pool.submit(self._load, i)
                self.inflight[("eye", i)] = fut
                fut.add_done_callback(lambda _f, i=i: self._done(("eye", i)))
            return fut

    def _done(self, k: tuple) -> None:
        with self.lock:
            self.inflight.pop(k, None)

    def _remember(self, i: int, a: np.ndarray) -> None:
        with self.lock:
            self.mem[i] = a
            self.mem.move_to_end(i)
            while len(self.mem) > self.mem_cap:
                self.mem.popitem(last=False)

    # -- public ----------------------------------------------------------------------------------------------------------
    def get_lowres(self, i: int) -> np.ndarray:
        i = int(i)
        a = self.mem.get(i)
        if a is not None:
            with self.lock:
                self.stats["hit_mem"] += 1
                self.mem.move_to_end(i)
            return a
        a = self._submit(i).result()
        self._remember(i, a)
        return a

    def get_many(self, ids, timeout: float = 60.0) -> tuple[dict[int, np.ndarray], list[int], dict]:
        """Eyes' views of several tiles in parallel. Returns (arrays, dropped ids, per-call stats)."""
        out, futs, n_hit = {}, {}, 0
        for i in map(int, ids):
            a = self.mem.get(i)
            if a is not None:
                out[i] = a
                n_hit += 1
                with self.lock:
                    self.stats["hit_mem"] += 1
            elif i not in futs:
                n_hit += self._p(i).exists()
                futs[i] = self._submit(i)
        t0 = time.time()
        if futs:
            wait(list(futs.values()), timeout=timeout)
        dropped = []
        for i, f in futs.items():
            if f.done() and f.exception() is None:
                out[i] = f.result()
                self._remember(i, out[i])
            else:
                dropped.append(i)
        return out, dropped, {"wait_sec": time.time() - t0, "n": len(set(map(int, ids))), "cache_hits": n_hit}

    def prefetch(self, ids) -> None:
        for i in map(int, ids):
            if i not in self.mem and not self._p(i).exists():
                self._submit(i)

    def quirks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(tile [Q], crops [16, Q]) quirk shares of a tile already looked at (QUIRKS order)."""
        i = int(i)
        if i not in self.qmem:
            self._submit(i).result()
        return self.qmem[i]

    def native(self, i: int) -> np.ndarray:
        """uint8 [9, 1068, 1068]: tile i at native 10 m in the normalised space, fetched again from the archive (not cached: the
        archive is static, so a refetch is the same array; Moe 2026-12-09: packages refetch)."""
        dn, cloud, info = self._fetch(int(i))
        return to_u8(process(dn, info[4], cloud)["full"])

    def native_many(self, ids, workers: int | None = None):
        """Yields (id, native uint8 [9, 1068, 1068]) as fetched, in parallel; failed tiles yield (id, None)."""
        futs = {self.pool.submit(self.native, int(i)): int(i) for i in ids}
        from concurrent.futures import as_completed

        for f in as_completed(futs):
            try:
                yield futs[f], f.result()
            except Exception:  # noqa: BLE001
                yield futs[f], None

    def fetch_all(self, ids, desc: str = "fetch") -> list[int]:
        from tqdm import tqdm

        ids = [int(i) for i in ids if not self._p(int(i)).exists()]
        futs = {self._submit(i): i for i in ids}
        failed = []
        for f in tqdm(futs, total=len(futs), desc=desc, mininterval=10):
            try:
                f.result()
            except Exception:  # noqa: BLE001
                failed.append(futs[f])
        return failed

    def summary(self) -> dict:
        s = dict(self.stats)
        fl = np.array([r[1] for r in self.fetch_log if r[3] > 0]) if self.fetch_log else np.zeros(1)
        s.update(remote_p50=float(np.median(fl)) if len(fl) else 0.0, remote_p95=float(np.percentile(fl, 95)) if len(fl) else 0.0,
                 remote_mb=round(s["remote_bytes"] / 1e6, 1), n429_events=len(self.events429),
                 n429_pause_sec=float(sum(p for _, p in self.events429)))
        return s

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


def render(a: np.ndarray, composite: str = "432", channels_last: bool = True, gain: float = 1.0) -> np.ndarray:
    """A human-facing composite (brief 1.3) of uint8 normalised arrays: the three bands, as stored (DW space), optionally scaled."""
    ch = COMPOSITES[composite]
    x = a[..., ch] if channels_last else np.moveaxis(a[list(ch)], 0, -1)
    return np.clip(x.astype(np.float32) * gain, 0, 255).astype(np.uint8) if gain != 1.0 else np.ascontiguousarray(x)


# -- commands ----------------------------------------------------------------------------------------------------------------
def cmd_bench(n: int, workers: int, seed: int, cache: Path | None) -> None:
    """D1.2: n random world tiles, fetched cold (into a fresh bench cache), timed; bytes, seconds, 429s; one-tile process time."""
    import tempfile

    idx = load_index()
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.flatnonzero(idx.split.to_numpy() == "world"), n, replace=False)
    root = Path(cache) if cache else Path(tempfile.mkdtemp(prefix="s2l1c_bench_"))
    st = S2L1CStore(cache_dir=root, workers=workers, index=idx)
    t0 = time.time()
    failed = st.fetch_all(ids, "bench")
    wall = time.time() - t0
    fl = pd.DataFrame(st.fetch_log, columns=["idx", "sec", "attempts", "bytes", "n429", "process_sec"])
    s = st.summary()
    sizes = [st._p(i).stat().st_size for i in ids if st._p(i).exists()]
    rep = {"n": n, "workers": workers, "failed": len(failed), "wall_sec": round(wall, 1), "sec_per_tile_wall": round(wall / n, 3),
           "mb_per_tile": round(fl.bytes.mean() / 1e6, 2), "mb_per_s": round(fl.bytes.sum() / 1e6 / wall, 2),
           "fetch_sec_p50": round(fl.sec.median(), 2), "fetch_sec_p95": round(fl.sec.quantile(0.95), 2),
           "process_sec_mean": round(fl.process_sec.mean(), 3), "cache_kb_per_tile": round(np.mean(sizes) / 1e3, 1) if sizes else None,
           "footers_fetched": s["footer_fetch"], "footer_sec_total": round(s["footer_sec"], 1),
           "n429": int(fl.n429.sum()), "n429_pause_sec": s["n429_pause_sec"], "retries": s["retry"], "cache": str(root)}
    print(json.dumps(rep, indent=2))
    out = ROOT.parent / "notes" / "nineband" / "bench"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    fl.to_csv(out / f"fetch_{stamp}.csv", index=False)
    (out / f"bench_{stamp}.json").write_text(json.dumps(rep, indent=2))
    st.close()


def pool_ids(idx: pd.DataFrame, n: int | None = None) -> np.ndarray:
    """The pool's tile ids in pool order (the first n: the walker's pool_n)."""
    ids = np.flatnonzero(idx.split.to_numpy() == "pool")
    ids = ids[np.argsort(idx.pool_rank.to_numpy()[ids])]
    return ids[:n] if n else ids


def pack_paths(cache: Path, n: int) -> tuple[Path, Path]:
    return cache / f"pool_{n}.npy", cache / f"pool_{n}.ids.npy"


def cmd_pack(n: int | None) -> None:
    """The pool's eye views in one contiguous uint8 array [P, 256, 256, 9] (pool order) beside the cache, for re-indexing by
    sequential reads (agent/walk9.py uses it when its ids match the walk's pool). Built from the cache: fetch the pool first."""
    idx = load_index()
    ids = pool_ids(idx, n)
    st = S2L1CStore(index=idx, workers=8)
    a, ip = pack_paths(st.cache, len(ids))
    tmp = a.with_suffix(f".part{os.getpid()}.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(ids), LOW_PX, LOW_PX, len(BANDS)))
    from tqdm import tqdm

    for k0 in tqdm(range(0, len(ids), 256), desc="pack", mininterval=10):
        got, dropped, _ = st.get_many(ids[k0 : k0 + 256], timeout=None)
        assert not dropped, f"{len(dropped)} pool tiles could not be loaded: fetch the pool first"
        arr[k0 : k0 + 256] = np.stack([got[int(i)] for i in ids[k0 : k0 + 256]])
    arr.flush()
    del arr
    os.replace(tmp, a)
    np.save(ip, ids)
    print(f"packed {len(ids)} pool tiles -> {a} ({a.stat().st_size / 1e9:.1f} GB)")
    st.close()


def cmd_roundtrip(n: int, seed: int) -> None:
    """Gate 1: on n real tiles, DN -> normalised float -> DN (the 1-DN gate) and DN -> uint8 -> DN (the storage step, reported)."""
    idx = load_index()
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.flatnonzero(idx.split.to_numpy() == "world"), n, replace=False)
    st = S2L1CStore(index=idx, workers=4)
    rows = []
    for i in ids:
        dn, cloud, info = st._fetch(int(i))
        off = OFFSET_DN if info[4] >= OFFSET_FROM_BASELINE else 0.0
        for b, name in enumerate(BANDS):
            a = dn[name].astype(np.float64)
            v = a > off  # valid and above the offset: the pixels the round trip can recover
            x = a[v] - off
            s = dw_normalise(x, band=b)
            back = dw_denormalise(s, band=b)
            backq = dw_denormalise(np.clip(np.rint(s * 255), 0, 255) / 255.0, band=b)
            e8 = np.abs(backq - x)
            rows.append({"idx": int(i), "band": BAND_NAMES[b], "baseline": float(st.base[i]), "n_px": int(v.sum()),
                         "float_max_dn": float(np.abs(back - x).max()) if x.size else 0.0,
                         "u8_p50_dn": float(np.median(e8)) if x.size else 0.0, "u8_p99_dn": float(np.percentile(e8, 99)) if x.size else 0.0,
                         "u8_max_dn": float(e8.max()) if x.size else 0.0, "dn_p50": float(np.median(x)) if x.size else 0.0})
    d = pd.DataFrame(rows)
    out = ROOT.parent / "notes" / "nineband"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "roundtrip.csv", index=False)
    g = d.groupby("band", sort=False).agg(float_max_dn=("float_max_dn", "max"), u8_p50_dn=("u8_p50_dn", "median"),
                                          u8_p99_dn=("u8_p99_dn", "median"), u8_max_dn=("u8_max_dn", "max"), dn_p50=("dn_p50", "median"))
    print(g.round(3).to_string())
    print(f"gate (float round trip <= 1 DN): {'PASS' if d.float_max_dn.max() <= 1.0 else 'FAIL'}  (max {d.float_max_dn.max():.2e} DN)")
    st.close()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    sp = sub.add_parser("split")
    sp.add_argument("--base", type=int, required=True)
    sp.add_argument("--pool", type=int, required=True)
    sp.add_argument("--seed", type=int, default=20261209)
    sb = sub.add_parser("bench")
    sb.add_argument("--n", type=int, default=64)
    sb.add_argument("--workers", type=int, default=8)
    sb.add_argument("--seed", type=int, default=1)
    sb.add_argument("--cache")
    sf = sub.add_parser("fetch")
    sf.add_argument("--split", default="pool")
    sf.add_argument("--n", type=int, help="only the first n tiles of the split (pool: in pool order, as the walker's pool_n)")
    sf.add_argument("--workers", type=int, default=8)
    sub.add_parser("footers").add_argument("--workers", type=int, default=8)
    sub.add_parser("pack").add_argument("--n", type=int, help="the first n pool tiles (default: the whole pool)")
    sr = sub.add_parser("roundtrip")
    sr.add_argument("--n", type=int, default=8)
    sr.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "index":
        idx = build_index()
        WORLD.mkdir(parents=True, exist_ok=True)
        idx.to_parquet(INDEX_PQ)
        print(idx.cover.value_counts().to_string())
    elif a.cmd == "split":
        idx = reserve(load_index(), a.base, a.pool, a.seed)
        idx.to_parquet(INDEX_PQ)
        cdir = ROOT.parent / "configs" / "nineband"
        cdir.mkdir(parents=True, exist_ok=True)
        for k, d in start_lists(idx, a.seed).items():
            d.to_csv(cdir / f"start_{k}.csv", index=False)
        (WORLD / "split.json").write_text(json.dumps({"seed": a.seed, "n_base": a.base, "n_pool": a.pool,
                                                      "counts": idx.split.value_counts().to_dict(), "time": time.strftime("%Y-%m-%d %H:%M")}, indent=2))
        print(idx.split.value_counts().to_string())
    elif a.cmd == "bench":
        cmd_bench(a.n, a.workers, a.seed, a.cache)
    elif a.cmd == "fetch":
        idx = load_index()
        ids = pool_ids(idx, a.n) if a.split == "pool" else np.flatnonzero(idx.split.to_numpy() == a.split)[: a.n]
        st = S2L1CStore(index=idx, workers=a.workers)
        failed = st.fetch_all(ids, f"fetch {a.split}")
        print(json.dumps({**st.summary(), "failed": len(failed)}, indent=2, default=str))
    elif a.cmd == "footers":
        idx = load_index()
        st = S2L1CStore(index=idx, workers=a.workers)
        urls = pd.unique(idx.parquet_url)
        from tqdm import tqdm

        list(tqdm(st.pool.map(st._footer, urls), total=len(urls), desc="footers", mininterval=10))
    elif a.cmd == "pack":
        cmd_pack(a.n)
    elif a.cmd == "roundtrip":
        cmd_roundtrip(a.n, a.seed)


if __name__ == "__main__":
    main()
