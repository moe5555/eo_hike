"""The nine-band walker (notes/brief_nineband_build.md, D2.1-D2.2): the two-eye walker on Major TOM Core-S2L1C, nine bands in Dynamic
World's normalised array, with a geographic or a thread compass, and a fixed step budget.

    python -m agent.walk9 configs/nineband/geo_curious.yaml --walk 0                 # runs/nineband/geo_curious/w000/
    python -m agent.walk9 configs/nineband/thread_null.yaml --walk 1 --steps 300 --phase smoke
    python -m agent.walk9 configs/nineband/geo_curious.yaml --walk 0 --resume        # continue from resume.pt (or start, if none)

The walker is walker v2 of generation 1 (agent/eyes.TwoEye: a glance and a 4 x 4 grid, top-4 pooling, w_glance 1, temperature 0.5),
with 9 input channels (in_ch) and its scales unchanged: the eyes' view is 256 px (~41.7 m/px), the glance 32 px (~333 m/px), the grid
crops 64 px area-averaged to 32 (~83 m/px). What changed from generation 1:
- the world: data/s2l1c_store.py (one acquisition per cell); no clock, no time offer; the acquisition date is metadata only;
- nav geo: agent/compass.py's eight offers at the radius the drive sets (the radius rule), unchanged, over the geographic world
  (the index minus the base sample and the pool);
- nav thread: agent/thread_compass.py, offers in the walker's own grid-eye latent space, the radius rule in neighbour ranks;
- the ending: a fixed step budget (`steps`), the same for every walk (end reason `budget`). There is no death;
- the device: CUDA, else Apple MPS, else CPU (`device: auto`).
The Null (choice: uniform) scores and logs every offer as the curious walker does; only the choice ignores interest. Its radius (or
rank) follows its own drive.

Writes <out>/: config.yaml, meta.json, steps.parquet, candidates.parquet, crops.parquet, train_crops.parquet, heldout.parquet,
crop_latents.npy, glance_latents.npy, glance_err.npy, memories.npz, ckpt_*.pt, final.pt, walk.json (the DONE marker), contact/*.jpg,
index_log.parquet (thread). While running: resume.pt and parts/ (removed at the end).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from agent import compass as CP
from agent.clock import choice_probs

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
HELDOUT_N, HELDOUT_SEED = 200, 12345
# walk.py's streams in walk.py's order (a stream depends only on its position), then the thread compass's shell draw
RNG_STREAMS = ("start", "neighbours", "offers", "landing", "choice", "init", "crops", "replay", "daydream", "compass", "radius", "time", "shell")


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def haversine_km(lat1, lon1, lat2, lon2):
    from data.tile_store import haversine_km as h

    return h(lat1, lon1, lat2, lon2)


def contact_sheet(store, page: pd.DataFrame, title: str, path: Path, th: int = 96, cols: int = 25, composite: str = "432") -> None:
    """The steps of one page as the walker saw them, in one named composite, the top crop outlined; label: step and radius/rank."""
    from PIL import Image, ImageDraw

    from data.s2l1c_store import render

    rows = int(np.ceil(len(page) / cols))
    lab, head = 12, 28
    im = Image.new("RGB", (cols * th, head + rows * (th + lab)), (250, 250, 248))
    dr = ImageDraw.Draw(im)
    dr.text((4, 4), title + f"  Composite {composite} (DW-normalised, as stored).", fill=(43, 43, 42))
    for k, r in enumerate(page.itertuples()):
        x0, y0 = (k % cols) * th, head + (k // cols) * (th + lab)
        a = render(store.get_lowres(int(r.tile_idx)), composite)
        im.paste(Image.fromarray(a).resize((th, th), Image.Resampling.BILINEAR), (x0, y0))
        c = int(r.top_crop)
        s = th // 4
        cx, cy = x0 + (c % 4) * s, y0 + (c // 4) * s
        dr.rectangle([cx, cy, cx + s - 1, cy + s - 1], outline=(0, 0, 0))
        dr.rectangle([cx + 1, cy + 1, cx + s - 2, cy + s - 2], outline=(255, 255, 255))
        sc = f"r{r.r_km:.0f}" if hasattr(r, "r_km") and np.isfinite(getattr(r, "r_km", np.nan)) else f"R{getattr(r, 'rank_R', np.nan):.0f}"
        dr.text((x0 + 2, y0 + th), f"{r.step} {sc}", fill=(43, 43, 42))
    im.save(path, quality=85)


def run(cfg: dict, out: Path, resume: bool = False, stop_after: int | None = None) -> Path:
    from agent.eyes import TwoEye
    from data.cache_cap import enforce
    from data.s2l1c_store import QUIRKS, S2L1CStore, cache_root
    from data.tile_store import World

    dev = pick_device(cfg.get("device", "auto"))
    seed = int(cfg["seed"])
    nav = cfg["nav"]
    assert nav in ("geo", "thread"), nav
    assert cfg.get("eye") == "two_eye" and int(cfg.get("in_ch", 9)) == 9, "the nine-band walker is the two-eye walker with in_ch 9"
    budget = int(cfg["steps"])
    out = Path(out)
    parts, contact = out / "parts", out / "contact"
    if resume and not (out / "resume.pt").exists():
        resume = False  # nothing to resume: start (the supervisor always passes --resume)
    if (out / "walk.json").exists() and resume:
        print(f"[{out.name}] already done (walk.json)", flush=True)
        return out
    out.mkdir(parents=True, exist_ok=True)
    if not resume:
        for d in (parts, contact):
            if d.exists():
                for f in d.glob("*"):
                    f.unlink()
        for f in list(out.glob("*.pt")) + [out / "walk.json"]:
            f.unlink(missing_ok=True)
    parts.mkdir(exist_ok=True)
    contact.mkdir(exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.set_num_threads(int(cfg.get("torch_threads", min(8, os.cpu_count() or 4))))

    # -- the world -----------------------------------------------------------------------------------------------------------
    store = S2L1CStore(cache_dir=cache_root(cfg), workers=int(cfg.get("fetch_workers", 8)), mem_low=int(cfg.get("mem_tiles", 3000)))
    idx = store.idx
    lat, lon = store.lat, store.lon
    split = idx.split.to_numpy()
    world = World(store, np.flatnonzero(split == "world"), "s2l1c_geo")
    pack = None
    pool = np.flatnonzero(split == "pool")
    pool = pool[np.argsort(idx.pool_rank.to_numpy()[pool])]
    if cfg.get("pool_n"):  # the first pool_n tiles in pool order (a pilot pool; nested in every larger one)
        pool = pool[: int(cfg["pool_n"])]
    t = int(cfg["start_idx"])
    assert split[t] == ("world" if nav == "geo" else "pool"), f"start tile {t} is in split {split[t]}"
    assert nav == "geo" or t in set(pool.tolist()), f"start tile {t} is not in the first {len(pool)} pool tiles"
    timeout = float(cfg.get("fetch_timeout", 60.0))
    pin = store.cache / "pins" / ("_".join(out.resolve().relative_to(RUNS.resolve()).parts) + ".txt") if out.resolve().is_relative_to(RUNS.resolve()) \
        else store.cache / "pins" / f"{out.name}.txt"
    cap_gb = cfg.get("cache_cap_gb")

    def get(ids: list[int], tmo: float | None = None):
        arrs, dropped, st = store.get_many(ids, timeout=timeout if tmo is None else tmo)
        keep = [i for i in ids if i in arrs]
        img = torch.from_numpy(np.stack([arrs[i] for i in keep])).to(dev) if keep else None
        st["dropped"] = dropped
        return img, keep, st

    def get_pool(ids: list[int]) -> torch.Tensor:
        """A slice of the pool in pool order, for the index: from the packed pool if there is one, else from the cache."""
        if pack is None:
            return get_all(ids)
        k0 = index.pos[int(ids[0])]
        return torch.from_numpy(np.ascontiguousarray(pack[k0 : k0 + len(ids)])).to(dev)

    def get_all(ids: list[int]) -> torch.Tensor:
        """Every tile, however long it takes (held-out set, re-embedding, the thread index); a failed fetch is tried once more and
        then raises its own error."""
        arrs, dropped, _ = store.get_many(ids, timeout=None)
        for i in dropped:
            arrs[i] = store.get_lowres(i)
        return torch.from_numpy(np.stack([arrs[i] for i in ids])).to(dev)

    meta = {"run_id": cfg.get("walk_id", out.name), "seed": seed, "git": git_hash(), "device": dev, "torch": torch.__version__,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "nav": nav, "condition": cfg.get("condition"), "budget": budget,
            "start_tile": t, "start_cell": str(idx.grid_cell[t]), "start_latlon": [float(lat[t]), float(lon[t])], "start_cover": str(idx.cover[t]),
            "world_size": len(world.pool), "pool_size": len(pool), "cache": str(store.cache), "split": json.loads((ROOT / "data" / "s2l1c" / "split.json").read_text())
            if (ROOT / "data" / "s2l1c" / "split.json").exists() else None}

    # -- random streams ------------------------------------------------------------------------------------------------------
    ss = dict(zip(RNG_STREAMS, np.random.SeedSequence(seed).spawn(len(RNG_STREAMS))))
    r_choice, r_compass, r_radius, r_shell = (np.random.default_rng(ss[k]) for k in ("choice", "compass", "radius", "shell"))
    torch.manual_seed(int(ss["init"].generate_state(1)[0]))
    gen, gen_replay = (torch.Generator(device=dev).manual_seed(int(ss[k].generate_state(1)[0])) for k in ("crops", "replay"))

    # -- the walker ----------------------------------------------------------------------------------------------------------
    te = TwoEye(cfg, dev)
    te.crop_quirk_cols = QUIRKS
    k_top = te.k_top
    sig = cfg.get("drive_signal", "interest_long")
    drive = CP.Drive(float(cfg.get("drive_alpha_short", cfg["ema_alpha"])), float(cfg.get("drive_alpha_long", 0.005)), cfg.get("drive_norm", "z_diff"))
    warm, drive_start = int(cfg.get("drive_warmup", 50)), int(cfg.get("drive_start", 0))
    delta, dead = float(cfg["radius_delta"]), float(cfg.get("radius_hysteresis", 0.0))
    uniform = cfg.get("choice", "softmax") == "uniform"
    if nav == "geo":
        lo_, hi_ = float(cfg["radius_min_km"]), float(cfg["radius_max_km"])
        snap_tol, snap_floor = float(cfg.get("snap_tol", 0.25)), float(cfg.get("snap_floor_km", 7.5))
        index = None
    else:
        from agent.thread_compass import ThreadIndex

        lo_ = float(cfg.get("rank_min", 1))
        hi_ = float(cfg["rank_max"]) if float(cfg["rank_max"]) >= 1 else float(cfg["rank_max"]) * (len(pool) - 1)  # < 1: a share of the pool
        index = ThreadIndex(pool, cfg, dev)
        reindex_every = int(cfg["reindex_every"])
        from data.s2l1c_store import pack_paths

        pa, pi = pack_paths(store.cache, len(pool))  # a packed pool (data/s2l1c_store.py pack): re-indexing by sequential reads
        pack = np.load(pa, mmap_mode="r") if pa.exists() and pi.exists() and np.array_equal(np.load(pi), pool) else None
        meta["pool_pack"] = str(pa) if pack is not None else None
    meta["compass"] = {"nav": nav, "drive_signal": sig, "min": lo_, "max": hi_, "delta": delta, "warmup": warm, "drive_start": drive_start,
                       **({"shell_tol": index.shell_tol, "query_space": index.query_space, "reindex_every": reindex_every} if index else {})}

    def next_scale(step: int) -> float:
        """The radius (km, geo) or the rank (thread) of the next offers, set by the drive (the radius rule)."""
        return lo_ if step <= warm else CP.radius(drive.d, lo_, hi_, delta, dead)

    def geo_offers(t: int, r: float, theta: float):
        return CP.offers(world, t, r, theta, max(snap_tol, snap_floor / r))

    # held-out tiles: the same 200 of the geographic world for every walk (errors of both eyes, every heldout_every steps)
    held_ids = np.sort(np.random.default_rng(HELDOUT_SEED).choice(world.pool, HELDOUT_N, replace=False)).tolist()
    pins_fixed = list(held_ids) + (pool.tolist() if nav == "thread" else [])

    def write_pin() -> None:
        tmp = pin.with_suffix(f".part{os.getpid()}")
        tmp.write_text("".join(store.cache_path(k) + "\n" for k in dict.fromkeys(pins_fixed + te.tiles)))
        os.replace(tmp, pin)

    write_pin()
    t_setup = time.time()
    held_x = get_all(held_ids)
    meta["heldout_fetch_sec"] = round(time.time() - t_setup, 1)
    held_log: list[dict] = []
    steps_log: list[dict] = []
    cand_log: list[dict] = []
    visits: dict[int, int] = {}
    heading, r_now, theta_now = None, lo_, (float(r_compass.uniform(0.0, 45.0)) if nav == "geo" else 0.0)
    q_info = None  # thread: (tile, top crop, latent at the choice) of the last choice: the next query
    t0 = time.time()
    step0 = 0

    def heldout_eval(step: int) -> None:
        eg, el = te.errors(held_x)
        held_log.append({"step": step, "heldout_mse": float(eg.mean()), "heldout_mse_glance": float(el.mean())})

    def resume_state(s1: int) -> dict:
        return {"step": s1, "t": t, "heading": heading, "r_now": r_now, "theta_now": theta_now, "q_info": q_info, "visits": visits,
                "te": te, "drive": drive, "held_log": held_log, "index": index.state() if index else None,
                "rng": {"choice": r_choice, "compass": r_compass, "radius": r_radius, "shell": r_shell},
                "torch_gen": {"crops": gen.get_state(), "replay": gen_replay.get_state()}, "torch_rng": torch.get_rng_state(),
                "elapsed": time.time() - t0, "meta": meta}

    if resume:
        R = torch.load(out / "resume.pt", weights_only=False, map_location=dev)
        step0, t, heading, r_now, theta_now, q_info, visits = R["step"], R["t"], R["heading"], R["r_now"], R["theta_now"], R["q_info"], R["visits"]
        te, drive = R["te"], R["drive"]
        te.crop_quirk_cols = QUIRKS
        held_log[:] = R["held_log"]
        if index:
            index.load_state(R["index"])
        r_choice, r_compass, r_radius, r_shell = (R["rng"][k] for k in ("choice", "compass", "radius", "shell"))
        gen.set_state(R["torch_gen"]["crops"].cpu())  # map_location moved the states to the device
        gen_replay.set_state(R["torch_gen"]["replay"].cpu())
        torch.set_rng_state(R["torch_rng"].cpu())
        t0 = time.time() - R["elapsed"]
        meta = {**R["meta"], "resumed": R["meta"].get("resumed", []) + [{"at_step": step0, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev}]}
        for f in parts.glob("*"):  # chunks written after the checkpoint are written again
            if int(f.stem.rsplit("_", 1)[1]) >= te.n_parts:
                f.unlink()
        for f in contact.glob("*.jpg"):
            if int(f.stem.split("_")[1].split("-")[0]) >= step0:
                f.unlink()
        write_pin()
        print(f"[{out.name}] resumed at step {step0} on {dev}", flush=True)
    else:
        heldout_eval(0)
        if index:
            rec = index.build(te.grid, get_pool, 0)
            print(f"[{out.name}] index built: {rec['P']} tiles in {rec['sec']:.1f} s ({rec['sec_per_1000']:.2f} s / 1000; loading {rec['sec_load']:.1f} s)", flush=True)
    te.crop_quirk_fn = lambda keys: np.stack([store.quirks(k)[1] for k in keys])
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    import faulthandler

    for step in range(step0, budget):
        ts = time.time()
        faulthandler.dump_traceback_later(900, exit=False)
        # -- offers --------------------------------------------------------------------------------------------------------
        tinfo = {}
        if nav == "geo":
            cands, cinfo = geo_offers(t, r_now, theta_now)
            n_turn = 0
            while not cands and n_turn < 20:  # every target dropped (open ocean all round): turn the compass
                n_turn += 1
                theta_now = float(r_compass.uniform(0.0, 360.0))
                cands, cinfo = geo_offers(t, r_now, theta_now)
            if not cands:
                cands = [int(c) for c in world.pool[world.tree.query(np.radians([[lat[t], lon[t]]]), k=9)[1][0]] if c != t][:8]
        else:
            if q_info is None:  # the first step: memory is empty, every crop's novelty is 0; the query is a crop of the start tile drawn at random
                x0, _, _ = get([t], 1800.0)
                c0 = int(r_shell.integers(16))
                q_info = (t, c0, te.encode(x0)["zg"][0, c0].detach())
            q = index.query_latent(q_info[0], q_info[1], q_info[2])
            cands, tinfo = index.offers(q, t, r_now, r_shell)
        n_cached = sum(store.cached(c) for c in cands)
        x, kept, fst = get(cands)
        n_redraw = 0
        if not kept:
            x, kept, fst2 = get(cands, 300.0)
            fst["wait_sec"] += fst2["wait_sec"]
            fst["dropped"] = fst2["dropped"]
        while not kept:
            n_redraw += 1
            if n_redraw > 50:
                raise RuntimeError(f"step {step}: no offer could be fetched after {n_redraw - 1} redraws")
            if nav == "geo":
                theta_now = float(r_compass.uniform(0.0, 360.0))
                cands, cinfo = geo_offers(t, r_now, theta_now)
            else:
                cands, tinfo = index.offers(q, t, r_now, r_shell)
            x, kept, fst2 = get(cands, 300.0)
            fst["wait_sec"] += fst2["wait_sec"]
            fst["dropped"] = fst["dropped"] + fst2["dropped"]
        keep = [c in set(kept) for c in cands]
        if nav == "thread":
            tinfo = {**tinfo, "rank": tinfo["rank"][keep], "dist": tinfo["dist"][keep]}
        cands = [c for c, k in zip(cands, keep) if k]
        C = len(cands)

        # -- signals and the choice ----------------------------------------------------------------------------------------
        sc = te.score(step, x, cands, set(te.tiles), bool(cfg.get("refresh_archive", "candidates") == "candidates"))
        I, I_long = sc["I"], sc["I_long"]
        p = choice_probs(I, float(cfg["temperature"]), uniform)
        j = int(r_choice.choice(C, p=p))
        c_dist = haversine_km(lat[t], lon[t], lat[cands], lon[cands])
        c_bear = CP.initial_bearing(lat[t], lon[t], lat[cands], lon[cands])
        cq = np.stack([store.quirks(c)[0] for c in cands])
        for c in range(C):
            cand_log.append({"step": step, "tile_idx": cands[c], "n_glance": sc["raw"]["glance"][c], "n": sc["raw"]["grid"][c], "g": sc["raw"]["g"][c],
                             "e": sc["raw"]["e"][c], "n_glance_z": sc["z"]["glance"][c], "n_z": sc["z"]["grid"][c], "g_z": sc["z"]["g"][c], "e_z": sc["z"]["e"][c],
                             "I": I[c], "I_long": I_long[c], "p": p[c], "chosen": c == j, "cand_km": c_dist[c], "bearing": c_bear[c],
                             "n_v1": sc["n_v1"][c],
                             **({"rank": int(tinfo["rank"][c]), "latent_dist": float(tinfo["dist"][c])} if nav == "thread" else {}),
                             **{f"q_{k}": float(v) for k, v in zip(QUIRKS, cq[c])}})
        prev, t = t, cands[j]
        top = int(torch.argmin(sc["rank"][j]).item())
        topk_cells = torch.nonzero(sc["rank"][j] < k_top).flatten().cpu().tolist()
        if step >= drive_start:
            drive.update(float({"interest": I[j], "interest_long": I_long[j]}[sig]))
        if t != prev:
            heading = float(CP.initial_bearing(lat[prev], lon[prev], lat[t], lon[t]))
        r_was, theta_was = r_now, theta_now
        if nav == "thread":
            q_info = (t, top, sc["enc"]["zg"][j, top].detach())
        if step + 1 < budget:
            r_now = next_scale(step + 1)
            if nav == "geo":
                theta_now = float(r_compass.uniform(0.0, 45.0))
                store.prefetch(geo_offers(t, r_now, theta_now)[0])  # the next offers are known now: fetching starts before training

        # -- train and remember ----------------------------------------------------------------------------------------------
        xj = x[j : j + 1]
        tr = te.train(step, xj, sc["n_crop"][j], gen, gen_replay)
        rec = {"step": step, **te.log_choice(j, sc)}
        te.remember(t, xj)
        visits[t] = visits.get(t, 0) + 1
        q_t = store.quirks(t)[0]
        rec.update(tile_idx=t, grid_cell=str(idx.grid_cell[t]), lat=float(lat[t]), lon=float(lon[t]), cover=str(idx.cover[t]),
                   acq_date=str(idx.timestamp[t])[:10], cloud_cover_meta=float(idx.cloud_cover[t]), baseline=store.baseline(t),
                   I=float(I[j]), I_long=float(I_long[j]), max_I=float(I.max()), p_chosen=float(p[j]), best_offer=bool(j == int(np.argmax(I))),
                   n_offers=C, topk_cells=",".join(map(str, topk_cells)), visit=visits[t], revisit=visits[t] > 1,
                   dist_km=float(haversine_km(lat[prev], lon[prev], lat[t], lon[t])) if step > 0 else 0.0,
                   heading=heading if heading is not None else np.nan, drive_x=float({"interest": I[j], "interest_long": I_long[j]}[sig]),
                   **{f"drive_{k}": v for k, v in drive.state().items() if k != "t"},
                   err_before=tr["err_before"], err_after=tr["err_after"], err_glance_before=tr["err_glance_before"], err_glance_after=tr["err_glance_after"],
                   fetch_sec=float(fst.get("wait_sec", 0.0)), n_cached=int(n_cached), n_new=int(len(fst.get("dropped", [])) + C - n_cached),
                   n_dropped=len(fst.get("dropped", [])), n_redraw=n_redraw, **{f"q_{k}": float(v) for k, v in zip(QUIRKS, q_t)})
        if nav == "geo":
            dr = list(cinfo["drop"])
            rec.update(r_km=r_was, theta=theta_was, rank_R=np.nan, n_drop_far=dr.count("far"), n_drop_dup=dr.count("dup"), n_drop_self=dr.count("self"))
        else:
            rec.update(r_km=np.nan, rank_R=r_was, rank_chosen=int(tinfo["rank"][j]), latent_dist=float(tinfo["dist"][j]), shell_lo=int(tinfo["shell_lo"]),
                       shell_hi=int(tinfo["shell_hi"]), d_nearest=tinfo["d_nearest"], d_median=tinfo["d_median"], index_age=step - (index.built_at or 0))
        rec["sec"] = time.time() - ts
        steps_log.append(rec)

        s1 = step + 1
        if s1 % int(cfg["reembed_every"]) == 0:
            te.reembed(get_all)
        if s1 % int(cfg["heldout_every"]) == 0:
            heldout_eval(s1)
        if index and s1 % reindex_every == 0 and s1 < budget:
            r = index.build(te.grid, get_pool, s1)
            print(f"[{out.name}] step {s1}: re-indexed {r['P']} tiles in {r['sec']:.1f} s", flush=True)
        if cap_gb and s1 % int(cfg.get("cap_every", 250)) == 0:
            enforce(float(cap_gb), store.cache)
        if s1 % 100 == 0:
            df = pd.DataFrame(steps_log[-100:])
            sc_ = f"r {df.r_km.median():.0f} km" if nav == "geo" else f"R {df.rank_R.median():.0f}"
            print(f"[{out.name}] step {s1}  {time.time() - t0:.0f}s  uniq {len(set(te.tiles))}  {sc_}  sec/step {df.sec.mean():.2f}  "
                  f"fetch {df.fetch_sec.mean():.2f}s  new/step {df.n_new.mean():.1f}  dropped {df.n_dropped.sum()}  err {df.err_before.mean():.4f}", flush=True)
        render_every = int(cfg.get("render_every", 500))
        if render_every and (s1 % render_every == 0 or s1 == budget):
            s_first = (s1 - 1) // render_every * render_every
            page = pd.DataFrame([r for r in steps_log if r["step"] >= s_first])
            contact_sheet(store, page, f"{cfg.get('walk_id', out.name)}: steps {s_first}-{s1 - 1}. Outline: top crop.", contact / f"steps_{s_first:05d}-{s1 - 1:05d}.jpg")
        if s1 % int(cfg["ckpt_every"]) == 0:
            torch.save({**te.state(), "step": s1}, out / f"ckpt_{s1:05d}.pt")
            if s1 < budget:
                te.flush(parts)
                k = te.n_parts - 1
                pd.DataFrame(steps_log).to_parquet(parts / f"steps_{k:03d}.parquet")
                pd.DataFrame(cand_log).to_parquet(parts / f"candidates_{k:03d}.parquet")
                steps_log.clear()
                cand_log.clear()
                write_pin()
                fn, te.crop_quirk_fn = te.crop_quirk_fn, None  # a closure over the store: not part of the state
                torch.save(resume_state(s1), out / "resume.tmp")
                te.crop_quirk_fn = fn
                os.replace(out / "resume.tmp", out / "resume.pt")
                if stop_after is not None and s1 >= stop_after:
                    print(f"[{out.name}] stopped after the checkpoint at step {s1} (stop_after)", flush=True)
                    store.close()
                    return out
    faulthandler.cancel_dump_traceback_later()

    # -- the end: the step budget ----------------------------------------------------------------------------------------------
    if te.n_parts:
        steps_log[:0] = [r for k in range(te.n_parts) for r in pd.read_parquet(parts / f"steps_{k:03d}.parquet").to_dict("records")]
        cand_log[:0] = [r for k in range(te.n_parts) for r in pd.read_parquet(parts / f"candidates_{k:03d}.parquet").to_dict("records")]
    sl = pd.DataFrame(steps_log)
    sl.to_parquet(out / "steps.parquet")
    pd.DataFrame(cand_log).to_parquet(out / "candidates.parquet")
    pd.DataFrame(held_log).to_parquet(out / "heldout.parquet")
    if index:
        pd.DataFrame(index.log).to_parquet(out / "index_log.parquet")
    torch.save({**te.state(), "step": budget, "norms": {k: v.state() for k, v in te.norms.items()}}, out / "final.pt")
    te.reembed(get_all)
    te.save_logs(out, None)
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1), store=store.summary())
    pd.DataFrame(store.fetch_log, columns=["tile_idx", "sec", "attempts", "bytes", "n429", "process_sec"]).to_parquet(out / "fetches.parquet")
    walk = {"walk_id": cfg.get("walk_id", out.name), "condition": cfg.get("condition"), "nav": nav, "seed": seed, "start_idx": int(cfg["start_idx"]),
            "steps": len(sl), "end_reason": "budget", "unique_tiles": int(sl.tile_idx.nunique()), "revisit_share": float(sl.revisit.mean()),
            "seconds": round(time.time() - t0, 1), "sec_per_step": round(float(sl.sec.mean()), 3), "device": dev, "git": meta["git"]}
    meta["walk"] = walk
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "walk.json").write_text(json.dumps(walk, indent=2))  # the DONE marker
    pin.unlink(missing_ok=True)
    (out / "resume.pt").unlink(missing_ok=True)
    for f in parts.glob("*"):
        f.unlink()
    parts.rmdir()
    store.close()
    print(f"[{out.name}] done: {len(sl)} steps, {walk['unique_tiles']} tiles, {time.time() - t0:.0f} s -> {out}", flush=True)
    return out


def main() -> None:
    import faulthandler
    import signal

    if hasattr(signal, "SIGUSR1"):  # POSIX only (Windows has none)
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--walk", type=int, required=True, help="row of the config's start list: the start tile; seed = walk unless --seed")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int, help="the step budget (default: the config's)")
    ap.add_argument("--phase", default="nineband", help="runs/<phase>/<condition>/w<walk>/")
    ap.add_argument("--resume", action="store_true", help="continue from resume.pt if there is one, else start")
    ap.add_argument("--stop-after", type=int, help="tests: end the process after the checkpoint at this step")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (YAML values), recorded in config.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    if a.steps is not None:
        cfg["steps"] = a.steps
    sl = pd.read_csv(ROOT / cfg["start_list"])
    cfg["start_idx"] = int(sl.idx.iloc[a.walk])
    cfg["seed"] = a.walk if a.seed is None else a.seed
    cfg["walk_id"] = f"{cfg['condition']}_w{a.walk:03d}"
    run(cfg, RUNS / a.phase / cfg["condition"] / f"w{a.walk:03d}", resume=a.resume, stop_after=a.stop_after)


if __name__ == "__main__":
    main()
