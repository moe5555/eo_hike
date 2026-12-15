"""The embedding world (notes/brief_embedding_navigation.md): a random sample of the Landsat 1 archive, embedded by an autoencoder trained
on that sample, as the space a wanderer moves through instead of latitude and longitude.

    python data/landsat1_embed.py sample             # 300,000 (cell, date) tiles, uniform over the clock world's acquisitions -> pool.parquet
    python data/landsat1_embed.py fetch [--n N]      # read them into the Touro cache (resumable; --n: only the first N, a timing test)
    python data/landsat1_embed.py quirks             # every pool tile's quirk shares from its cache file -> quirks.parquet

Everything lands in EMBED (/Volumes/Touro/MASat/embed/), not in the repository: the cache is about 75 GB.

Choices (Moe, 2026-12-15): trained on Landsat 1 itself; no time component (a tile is a point, its date only a label); about 300k random
tiles; sampled uniformly over (cell, date) pairs, so the archive's own weighting stays (cells imaged often and the early mission are
over-represented, as they are in the archive). The pool is the clock world's acquisitions (one product per date). The start tile of every
walk (cell 479U_839L, idx 446545, its first acquisition) is added to the pool if the draw missed it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from data.landsat1_store import CACHE, CLOCK, QUIRK_COLS, Landsat1ClockStore, image_key  # noqa: E402

EMBED = Path("/Volumes/Touro/MASat/embed")
POOL_PQ = EMBED / "pool.parquet"
N_POOL, POOL_SEED = 300_000, 20261215
START_IDX = 446545  # 479U_839L, the archive's first scene (every walk is born here)
WORKERS = 16


def store(workers: int = WORKERS) -> Landsat1ClockStore:
    assert EMBED.parent.exists(), f"{EMBED.parent} is not mounted"
    return Landsat1ClockStore(cache_dir=EMBED / "cache", workers=workers)


def cmd_sample() -> None:
    ck_start = np.load(CLOCK / "start.npy")
    n_acq = int(ck_start[-1])
    rng = np.random.default_rng(POOL_SEED)
    e = np.sort(rng.choice(n_acq, N_POOL, replace=False))
    cell = np.searchsorted(ck_start, e, side="right") - 1
    rank = e - ck_start[cell]
    key = image_key(cell, rank)
    k0 = int(image_key(START_IDX, 0))
    added = k0 not in set(key.tolist())
    if added:
        key, cell, rank = np.append(key, k0), np.append(cell, START_IDX), np.append(rank, 0)
    idx = pd.read_parquet(ROOT / "landsat1" / "index.parquet", columns=["grid_cell", "lat", "lon", "cover"])
    day, scene, night = (np.load(CLOCK / f"{n}.npy", mmap_mode="r") for n in ("day", "scene", "night"))
    ee = ck_start[cell] + rank
    pool = pd.DataFrame({"key": key, "cell": cell, "rank": rank, "grid_cell": idx.grid_cell.to_numpy()[cell], "lat": idx.lat.to_numpy()[cell],
                         "lon": idx.lon.to_numpy()[cell], "cover": idx.cover.to_numpy()[cell], "day": np.asarray(day)[ee],
                         "scene": np.asarray(scene)[ee], "night": np.asarray(night)[ee]})
    pool["date"] = pd.to_datetime(pool.day, unit="D").dt.strftime("%Y-%m-%d")
    EMBED.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(POOL_PQ)
    info = {"n_acquisitions": n_acq, "n_drawn": N_POOL, "seed": POOL_SEED, "start_key": k0, "start_added": added, "n_pool": len(pool),
            "n_cells": int(pool.cell.nunique()), "n_scenes": int(pool.scene.nunique()), "night": int(pool.night.sum()),
            "date_range": [pool.date.min(), pool.date.max()], "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (EMBED / "pool.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def cmd_fetch(n: int | None, workers: int) -> None:
    pool = pd.read_parquet(POOL_PQ)
    # the scene metadata already read for the Mac's cache (STAC item and MTL per scene) is copied, not asked for again
    src, dst = CACHE / "scenes", EMBED / "cache" / "scenes"
    dst.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in dst.glob("*.json")}
    for p in src.glob("*.json"):
        if p.name not in have:
            shutil.copy2(p, dst / p.name)
    if n:  # a timing test: the first n of a fixed shuffle, so it is a random sample of scenes
        pool = pool.sample(frac=1.0, random_state=0).head(n)
    keys = pool.sort_values(["scene", "key"]).key.tolist()  # by scene: one scene's metadata is read once, while it is in memory
    st = store(workers)
    t0 = time.time()
    failed = st.fetch_all(keys, desc="embed pool")
    dt = time.time() - t0
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "asked": len(keys), "failed": len(failed), "seconds": round(dt, 1),
           "per_sec": round(st.stats["remote"] / dt, 2) if dt else None, "stats": st.stats}
    with open(EMBED / "fetch_log.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    if failed:
        pd.DataFrame({"key": failed}).to_parquet(EMBED / f"fetch_failed_{time.strftime('%Y%m%d_%H%M')}.parquet")
    print(json.dumps(rec, indent=1, default=str))


def cmd_quirks() -> None:
    pool = pd.read_parquet(POOL_PQ)
    st = store(1)
    rows = np.full((len(pool), len(QUIRK_COLS)), np.nan, np.float32)
    ok = np.zeros(len(pool), bool)
    for i, k in enumerate(pool.key.to_numpy()):
        p = st._p(int(k))
        if p.exists():
            with np.load(p) as z:
                rows[i] = z["q_cell"]
            ok[i] = True
    q = pd.concat([pool[["key"]], pd.DataFrame(rows, columns=list(QUIRK_COLS))], axis=1).assign(cached=ok)
    q.to_parquet(EMBED / "quirks.parquet")
    print(f"quirks: {ok.sum()} of {len(pool)} tiles cached")


# -- the map: an autoencoder of the glance, trained on the pool, frozen -------------------------------------------------------------
GLANCES = EMBED / "glances.npy"  # uint8 [N, 32, 32, 3], pool order; rows of tiles not cached are zero and flagged in glances_ok.npy
EMB = EMBED / "embedding.npy"  # float32 [N, 64], L2-normalised, pool order
MAP_PT = EMBED / "map.pt"
CALIB = EMBED / "calibration.json"
TRAIN_SEED, EPOCHS, BATCH, LR, VAL_FRAC = 20261215, 20, 256, 1e-3, 0.02


def _glance_rows(args: tuple[list[int], str]) -> tuple[np.ndarray, np.ndarray]:
    """One worker: the glance of each key (the walker's view, area-averaged to 32 px, as agent/eyes.glances), from its cache file."""
    import torch
    import torch.nn.functional as F

    from data.landsat1_store import render

    keys, cache = args
    st = Landsat1ClockStore(cache_dir=cache, workers=1)
    out, ok = np.zeros((len(keys), 32, 32, 3), np.uint8), np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        p = st._p(int(k))
        if not p.exists():
            continue
        with np.load(p) as z:
            a = render(z["toa"])
        x = torch.from_numpy(a).permute(2, 0, 1)[None].float()
        g = F.interpolate(x, size=(32, 32), mode="area")[0].permute(1, 2, 0)
        out[i], ok[i] = g.round().clamp(0, 255).to(torch.uint8).numpy(), True
    return out, ok


def cmd_glances(procs: int = 6) -> None:
    from multiprocessing import Pool

    pool = pd.read_parquet(POOL_PQ)
    keys = pool.key.tolist()
    chunks = [(keys[i : i + 2000], str(EMBED / "cache")) for i in range(0, len(keys), 2000)]
    t0 = time.time()
    with Pool(procs) as P:
        res = P.map(_glance_rows, chunks)
    g = np.concatenate([r[0] for r in res])
    ok = np.concatenate([r[1] for r in res])
    np.save(GLANCES, g)
    np.save(EMBED / "glances_ok.npy", ok)
    print(f"glances: {ok.sum()} of {len(ok)} in {time.time() - t0:.0f}s")


def cmd_train(epochs: int = EPOCHS) -> None:
    """The map's autoencoder: the eyes' ConvAE (agent/model.py, 64-d) on the glances of every cached pool tile, MSE, Adam, fixed epochs,
    2 % held out for the loss curve only. Seeded; trained once, then frozen."""
    import torch

    from agent.model import ConvAE

    torch.manual_seed(TRAIN_SEED)
    torch.set_num_threads(4)
    dev = "cpu"  # deterministic, so the map can be rebuilt (MPS is not); the network is small
    g = np.load(GLANCES)
    ok = np.load(EMBED / "glances_ok.npy")
    rows = np.flatnonzero(ok)
    rng = np.random.default_rng(TRAIN_SEED)
    rng.shuffle(rows)
    n_val = int(len(rows) * VAL_FRAC)
    val, tr = np.sort(rows[:n_val]), rows[n_val:]
    X = torch.from_numpy(g).permute(0, 3, 1, 2).contiguous()  # uint8, on the CPU; batches go to the device as float
    xv = X[val].float().div(255).to(dev)
    m = ConvAE().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    log = []
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr)
        m.train()
        tot, nb = 0.0, 0
        for i in range(0, len(perm), BATCH):
            xb = X[perm[i : i + BATCH]].float().div(255).to(dev)
            loss = torch.mean((m(xb) - xb) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
        m.eval()
        with torch.no_grad():
            lv = float(np.mean([torch.mean((m(xv[i : i + 1024]) - xv[i : i + 1024]) ** 2).item() for i in range(0, len(xv), 1024)]))
        log.append({"epoch": ep + 1, "train_mse": tot / nb, "val_mse": lv, "sec": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
    torch.save({"model": m.cpu().state_dict(), "log": log, "n_train": len(tr), "n_val": n_val, "seed": TRAIN_SEED, "epochs": epochs,
                "batch": BATCH, "lr": LR, "device": dev}, MAP_PT)
    pd.DataFrame(log).to_csv(EMBED / "map_train.csv", index=False)


def cmd_embed() -> None:
    """Every pool tile's map vector: the frozen encoder's 64-d latent of its glance, L2-normalised (novelty sees unit latents too)."""
    import torch

    from agent.model import ConvAE

    m = ConvAE()
    m.load_state_dict(torch.load(MAP_PT)["model"])
    m.eval()
    g = np.load(GLANCES)
    ok = np.load(EMBED / "glances_ok.npy")
    z = np.zeros((len(g), 64), np.float32)
    with torch.no_grad():
        for i in range(0, len(g), 4096):
            x = torch.from_numpy(g[i : i + 4096]).permute(0, 3, 1, 2).float().div(255)
            z[i : i + 4096] = m.encode(x).numpy()
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    z[~ok] = np.nan
    np.save(EMB, z)
    print(f"embedded {ok.sum()} tiles")


def _haversine(la1, lo1, la2, lo2):
    from data.landsat1_world import haversine_km

    return haversine_km(la1, lo1, la2, lo2)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1.0, 1.0)))


def cmd_calibrate(seed: int = 20261215) -> None:
    """alpha_min and alpha_max: the map's angle of a real 15 km and a real 2,000 km step, as the latent walks calibrated theirs.
    - alpha_min: median angle between pool tiles of the same scene (same pass, same date) whose cells are 15 km +- 25 % apart (the
      compass's snap tolerance): a sideways step on the planet shows the neighbour at the clock's date, so mostly the same pass.
    - alpha_max: median angle between pool tiles 2,000 km +- 25 % apart, acquired within 9 days of each other (half an 18-day cycle):
      the planet's far step under the clock.
    Also, for reading the map: the nearest-neighbour angle, the angle of random pairs, and the hubness of the 8-NN graph (sample)."""
    from sklearn.neighbors import BallTree

    pool = pd.read_parquet(POOL_PQ)
    z = np.load(EMB)
    ok = np.isfinite(z[:, 0])
    P = pool[ok].reset_index(drop=True)
    Z = z[ok]
    rng = np.random.default_rng(seed)
    # same-scene pairs at 15 km
    tree = BallTree(np.radians(P[["lat", "lon"]].to_numpy()), metric="haversine")
    ind, dist = tree.query_radius(np.radians(P[["lat", "lon"]].to_numpy()), r=18.75 / 6371.0088, return_distance=True)
    a_rows, b_rows, d_km = [], [], []
    sc = P.scene.to_numpy()
    for i, (nb, dd) in enumerate(zip(ind, dist)):
        dk = dd * 6371.0088
        m = (nb > i) & (dk >= 11.25) & (sc[nb] == sc[i])
        a_rows += [i] * int(m.sum())
        b_rows += nb[m].tolist()
        d_km += dk[m].tolist()
    a_rows, b_rows = np.array(a_rows), np.array(b_rows)
    ang15 = _angle(Z[a_rows], Z[b_rows])
    # far pairs at 2,000 km within 9 days
    n = 4_000_000
    i, j = rng.integers(len(P), size=n), rng.integers(len(P), size=n)
    dk = _haversine(P.lat.to_numpy()[i], P.lon.to_numpy()[i], P.lat.to_numpy()[j], P.lon.to_numpy()[j])
    dd = np.abs(P.day.to_numpy()[i] - P.day.to_numpy()[j])
    far = (dk >= 1500) & (dk <= 2500) & (dd <= 9)
    ang2000 = _angle(Z[i[far]], Z[j[far]])
    rnd = _angle(Z[i[:200_000]], Z[j[:200_000]])
    # nearest neighbours and hubness on a sample of queries (exact, by dot product)
    import torch

    Zt = torch.from_numpy(Z)
    q = rng.choice(len(P), 1000, replace=False)  # 1,000 x 300k cosines: 1.2 GB
    cs = Zt[q] @ Zt.T
    cs[torch.arange(len(q)), torch.from_numpy(q)] = -2.0
    top = cs.topk(8, dim=1)
    nn1 = np.degrees(np.arccos(np.clip(top.values[:, 0].numpy(), -1, 1)))
    nn8 = np.degrees(np.arccos(np.clip(top.values[:, 7].numpy(), -1, 1)))
    a_min, a_max = float(np.median(ang15)), float(np.median(ang2000))

    def qs(a):
        return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in (5, 25, 50, 75, 95)}

    # how many tiles lie in the shell at alpha_min and alpha_max (offers need 8), from the same queries
    ang_q = np.degrees(np.arccos(np.clip(cs.numpy(), -1, 1)))
    shell = {f"{nm}": qs(((ang_q >= a / 1.25) & (ang_q <= a * 1.25)).sum(1)) for nm, a in (("alpha_min", a_min), ("alpha_max", a_max))}
    out = {"alpha_min_deg": a_min, "alpha_max_deg": a_max, "n_pairs_15km_same_scene": int(len(ang15)), "n_pairs_2000km_9d": int(len(ang2000)),
           "angle_15km": qs(ang15), "angle_2000km": qs(ang2000), "angle_random_pairs": qs(rnd), "nn1_angle": qs(nn1), "nn8_angle": qs(nn8),
           "tiles_in_shell": shell, "n_tiles": int(len(P)), "seed": seed, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    CALIB.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "fetch", "quirks", "glances", "train", "embed", "calibrate"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    if a.cmd == "sample":
        cmd_sample()
    elif a.cmd == "fetch":
        cmd_fetch(a.n, a.workers)
    elif a.cmd == "quirks":
        cmd_quirks()
    elif a.cmd == "glances":
        cmd_glances()
    elif a.cmd == "train":
        cmd_train(a.epochs)
    elif a.cmd == "embed":
        cmd_embed()
    else:
        cmd_calibrate()


if __name__ == "__main__":
    main()
