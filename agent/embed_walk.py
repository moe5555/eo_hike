"""Experiment 19: the wanderer in the embedding world (notes/brief_embedding_navigation.md; Moe's decisions of 2026-12-15).

    python -m agent.embed_walk configs/19_embed/e19_curious.yaml --seed 0
    python -m agent.embed_walk configs/19_embed/e19_null.yaml --seed 0
    ... --steps 20 --name smoke      # a quick test (never a result)

The world (data/landsat1_embed.py, on Touro): 300,001 Landsat 1 tiles, uniform over the archive's (cell, date) pairs, each a point on the
unit sphere of a 64-d map: the frozen encoder of an autoencoder trained on the glances of the pool. No clock and no time offer: a tile's
date is only a label. Latitude and longitude are logged, never used.

The horizon: eight offers at an angle alpha from the current tile. alpha follows the drive exactly as the radius did on the planet
(agent/compass.radius, r_min..r_max), mapped log-linearly onto [alpha_min, alpha_max] (calibration.json: the map's angle of a real 15 km
and a real 2,000 km step). The map is discrete, so there are no bearings to lay targets on: the offers are eight tiles drawn at random
(stream "compass") from the shell of tiles at alpha +- snap_tol * alpha (the planet's snap tolerance). If the shell holds fewer than
eight, it is topped up by the tiles closest to it in log angle, and the step logs how many were inside (n_shell). The current tile is never
offered; tiles visited before may be.

The walker: the two-eye compass walker of agent/walk.py (TwoEye, the drive on interest_long, the radius rule with its warm-up, softmax or
uniform choice, the named random streams, re-embedding every reembed_every steps), as in agent/latent_walk.py. Its eyes are its own,
grown from random weights; the map is not the walker's and does not learn.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import clock as CL  # noqa: E402
from agent import compass as CP  # noqa: E402
from agent.walk import RNG_STREAMS  # noqa: E402
from data import landsat1_embed as E  # noqa: E402
from data.landsat1_store import QUIRK_COLS  # noqa: E402

N_OFFERS = 8
QI = {c: i for i, c in enumerate(QUIRK_COLS)}
STRIPE = [QI[f"stripe_{b}"] for b in ("green", "red", "nir08")]  # the three bands the view shows
AT255 = [QI[f"at255_{b}"] for b in ("green", "red", "nir08")]


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def haversine_km(la1, lo1, la2, lo2):
    from data.landsat1_world import haversine_km as h

    return h(la1, lo1, la2, lo2)


class EmbedWorld:
    """The pool, its map vectors and the Touro store. Rows are pool rows; a tile is addressed by its row."""

    def __init__(self, dev: str) -> None:
        self.pool = pd.read_parquet(E.POOL_PQ)
        z = np.load(E.EMB)
        self.ok = np.isfinite(z[:, 0])  # tiles that could not be fetched have no map vector and are never offered
        self.Z = torch.from_numpy(np.nan_to_num(z, nan=0.0))
        self.key = self.pool.key.to_numpy()
        self.lat, self.lon = self.pool.lat.to_numpy(), self.pool.lon.to_numpy()
        self.row_of = {int(k): i for i, k in enumerate(self.key)}
        self.store = E.store(workers=4)
        self.dev = dev
        self.cal = json.loads(E.CALIB.read_text())

    def angles(self, r: int) -> np.ndarray:
        """Angle in degrees from tile r to every tile; inf for itself and for tiles without a map vector."""
        c = (self.Z @ self.Z[r]).clamp(-1.0, 1.0).numpy()
        a = np.degrees(np.arccos(c))
        a[~self.ok] = np.inf
        a[r] = np.inf
        return a

    def offers(self, r: int, alpha: float, tol: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
        """Eight rows at angle alpha +- tol * alpha from row r (random among the shell), topped up by the closest in log angle."""
        a = self.angles(r)
        shell = np.flatnonzero((a >= alpha * (1 - tol)) & (a <= alpha * (1 + tol)))
        if len(shell) >= N_OFFERS:
            pick = rng.choice(shell, N_OFFERS, replace=False)
        else:
            out = np.setdiff1d(np.flatnonzero(np.isfinite(a)), shell)
            gap = np.abs(np.log(a[out] / alpha))
            fill = out[np.argsort(gap, kind="stable")[: N_OFFERS - len(shell)]]
            pick = np.concatenate([rng.permutation(shell), fill])
        return pick, a[pick], int(len(shell))

    def get(self, rows) -> torch.Tensor:
        keys = [int(self.key[i]) for i in rows]
        arrs, dropped, _ = self.store.get_many(keys, timeout=600.0)
        assert not dropped, f"tiles missing from the Touro cache: {dropped[:5]}"
        return torch.from_numpy(np.stack([arrs[k] for k in keys])).to(self.dev)

    def quirks(self, rows) -> np.ndarray:
        return np.stack([self.store.quirk_row(int(self.key[i])) for i in rows])


def qcols(q: np.ndarray) -> dict:
    """The few quirk shares the logs carry per tile: fill, cloud, the stripiest and the most saturated of the three seen bands."""
    return {"q_fill": q[:, QI["fill"]], "q_cloud": q[:, QI["cloud"]], "q_stripe": np.nanmax(q[:, STRIPE], 1), "q_at255": np.nanmax(q[:, AT255], 1)}


def run(cfg_path: Path, seed: int, steps: int | None, name: str | None) -> Path:
    from agent.eyes import TwoEye

    cfg_threads = 3
    torch.set_num_threads(cfg_threads)
    dev = "cpu"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["seed"] = seed
    cap = int(steps or cfg["steps"])
    od = ROOT / "runs" / "landsat1" / f"{name or cfg_path.stem}_s{seed}"
    od.mkdir(parents=True, exist_ok=True)
    (od / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    W = EmbedWorld(dev)
    a_min, a_max = float(W.cal["alpha_min_deg"]), float(W.cal["alpha_max_deg"])
    choice = cfg.get("choice", "softmax")
    assert choice in ("softmax", "uniform", "argmax"), choice
    uniform, argmax = choice == "uniform", choice == "argmax"  # argmax (e19b): the most interesting offer, ties to the first
    temp = float(cfg["temperature"])
    refresh = cfg.get("refresh_archive", "none") == "candidates"
    r_min, r_max = float(cfg["radius_min_km"]), float(cfg["radius_max_km"])
    delta, dead = float(cfg["radius_delta"]), float(cfg.get("radius_hysteresis", 0.0))
    warm, drive_start = int(cfg.get("drive_warmup", 50)), int(cfg.get("drive_start", 0))
    a_short = float(cfg.get("drive_alpha_short", cfg["ema_alpha"]))
    a_long = float(cfg.get("drive_alpha_long", cfg.get("ema_alpha_long", 0.002)))
    tol = float(cfg.get("snap_tol", 0.25))
    reembed_every = int(cfg["reembed_every"])

    def alpha_of(r_km: float) -> float:
        u = math.log(r_km / r_min) / math.log(r_max / r_min)
        return a_min * (a_max / a_min) ** u

    def next_radius(step: int) -> float:
        return r_min if step <= warm else CP.radius(drive.d, r_min, r_max, delta, dead)

    ss = dict(zip(RNG_STREAMS, np.random.SeedSequence(seed).spawn(len(RNG_STREAMS))))
    r_choice, r_compass = (np.random.default_rng(ss[k]) for k in ("choice", "compass"))
    torch.manual_seed(int(ss["init"].generate_state(1)[0]))
    gen, gen_replay = (torch.Generator(device=dev).manual_seed(int(ss[k].generate_state(1)[0])) for k in ("crops", "replay"))
    te = TwoEye(cfg, dev)
    te.crop_quirk_fn = lambda keys: np.stack([W.store.crop_quirk_rows(int(W.key[k])) for k in keys])
    te.crop_quirk_cols = QUIRK_COLS
    drive = CP.Drive(a_short, a_long, cfg.get("drive_norm", "z_diff"))

    start = W.row_of[int(cfg["start_key"])]
    assert W.ok[start], "the start tile has no map vector"
    cur, r_now = start, r_min
    meta = {"experiment": 19, "config": str(cfg_path.relative_to(ROOT)), "seed": seed, "git": git_hash(), "steps_cap": cap, "start_key": int(W.key[start]),
            "start_cell": str(W.pool.grid_cell[start]), "start_date": str(W.pool.date[start]), "pool": json.loads((E.EMBED / "pool.json").read_text()),
            "n_mapped": int(W.ok.sum()), "calibration": W.cal, "alpha_min_deg": a_min, "alpha_max_deg": a_max, "snap_tol": tol,
            "choice": choice, "torch": torch.__version__, "torch_threads": cfg_threads,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (od / "meta.json").write_text(json.dumps(meta, indent=1, default=str))

    steps_log, offers_log = [], []
    t0 = time.time()
    for step in range(cap):
        ts = time.time()
        alpha = alpha_of(r_now)
        rows, ang, n_shell = W.offers(cur, alpha, tol, r_compass)
        x = W.get(rows)
        sc = te.score(step, x, rows.tolist(), set(te.tiles), refresh)
        I, I_long = sc["I"], sc["I_long"]
        p = CL.choice_probs(I, temp, uniform)
        if argmax:  # one-hot on the best offer; the choice stream still draws once, so the other streams stay aligned with softmax walks
            p = np.eye(len(rows))[int(np.argmax(I))]
        j = int(r_choice.choice(len(rows), p=p))
        q = W.quirks(rows)
        qc = qcols(q)
        km = haversine_km(W.lat[cur], W.lon[cur], W.lat[rows], W.lon[rows])
        for c in range(len(rows)):
            offers_log.append({"step": step, "row": int(rows[c]), "key": int(W.key[rows[c]]), "angle_deg": float(ang[c]), "in_shell": c < n_shell,
                               "km": float(km[c]), "lat": float(W.lat[rows[c]]), "lon": float(W.lon[rows[c]]), "date": W.pool.date[rows[c]],
                               "night": bool(W.pool.night[rows[c]]), "I": I[c], "I_long": I_long[c], "p": p[c], "chosen": c == j,
                               "z_glance": sc["z"]["glance"][c], "z_grid": sc["z"]["grid"][c], "z_prog": sc["z"]["g"][c],
                               **{k: float(v[c]) for k, v in qc.items()}})
        prev, cur = cur, int(rows[j])
        if step >= drive_start:
            drive.update(float(I_long[j]))
        r_was = r_now
        r_now = next_radius(step + 1)
        xj = x[j : j + 1]
        rec = {"step": step, "p_chosen": float(p[j]), "best_offer": bool(j == int(np.argmax(I)))}
        tr = te.train(step, xj, sc["n_crop"][j], gen, gen_replay)
        rec.update(te.log_choice(j, sc))
        new = cur not in set(te.tiles)
        te.remember(cur, xj)
        rec.update(row=cur, key=int(W.key[cur]), cell=int(W.pool.cell[cur]), grid_cell=str(W.pool.grid_cell[cur]), lat=float(W.lat[cur]),
                   lon=float(W.lon[cur]), date=str(W.pool.date[cur]), night=bool(W.pool.night[cur]), new_tile=new, r_km=r_was, alpha_deg=alpha,
                   n_shell=n_shell, angle_step_deg=float(ang[j]), km_step=float(km[j]),
                   angle_from_start_deg=float(np.degrees(np.arccos(np.clip(float(W.Z[start] @ W.Z[cur]), -1, 1)))),
                   km_from_start=float(haversine_km(W.lat[start], W.lon[start], W.lat[cur], W.lon[cur])),
                   I=float(I[j]), I_long=float(I_long[j]), max_I=float(np.max(I)), **{f"drive_{k}": v for k, v in drive.state().items() if k != "t"},
                   **{k: v for k, v in tr.items()}, **{f"chosen_{k}": float(v[j]) for k, v in qc.items()}, sec=time.time() - ts)
        steps_log.append(rec)
        s1 = step + 1
        if s1 % reembed_every == 0:
            te.reembed(lambda ids: W.get(ids))
        if s1 % 100 == 0 or s1 == cap:
            df = pd.DataFrame(steps_log[-100:])
            print(f"[{od.name}] step {s1}  {time.time() - t0:.0f}s  tiles {len(set(te.tiles))}  alpha {df.alpha_deg.median():.2f}  "
                  f"km/step {df.km_step.median():.0f}  shell<8 {(df.n_shell < N_OFFERS).mean():.2f}", flush=True)
    s = pd.DataFrame(steps_log)
    o = pd.DataFrame(offers_log)
    s.to_parquet(od / "steps.parquet")
    o.to_parquet(od / "offers.parquet")
    te.save_logs(od, None)
    walk = {"steps": len(s), "end_reason": "capped", "unique_tiles": int(len(set([start] + s.row.tolist()))), "unique_cells": int(len(set(s.cell))),
            "median_alpha_deg": float(s.alpha_deg.median()), "median_km_step": float(s.km_step.median()), "share_shell_short": float((s.n_shell < N_OFFERS).mean()),
            "seconds": round(time.time() - t0, 1)}
    meta["walk"] = walk
    (od / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"[{od.name}] done: {walk}", flush=True)
    return od


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    p = Path(a.config)
    run(p if p.is_absolute() else ROOT / p, a.seed, a.steps, a.name)


if __name__ == "__main__":
    main()
