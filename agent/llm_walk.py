"""Experiment 17: LLM-directed areas (notes/brief_landsat_llm.md; Moe 2026-12-11). An LLM replaces the compass: each step it names an
area (centre and radius); up to n_offers images are drawn from that area, the wanderer's two eyes score them and it takes the most
interesting one (argmax). The area's mean interest goes back to the LLM as feedback.

    python -m agent.llm_walk configs/17_llm/e17_llm.yaml --persona curator --seed 0
    python -m agent.llm_walk configs/17_llm/e17_llm.yaml --persona random --seed 0 --steps 3 --name smoke

Personas (the system prompt; the brief's three, plus two controls, Moe 2026-12-11):
    curator, geographer, media_archaeologist   the brief's lenses
    neutral                                    the same LLM and loop with a prompt that names no lens (separates the persona from the LLM)
    random                                     no LLM: centre on a uniformly drawn indexed cell, radius log-uniform in [r_min, r_max]
                                               (the Null of the area choice; the image choice is the same wanderer)

What the LLM gets (Moe 2026-12-11, "coords + novelty"): its own past areas (centre, radius, number of images, area novelty), the tile
taken there (lat, lon, date), and where the wanderer is now. Never pixels, and never the quirks (as for the walker). It answers JSON
{lat, lon, radius_km, reason}; the radius is clamped to [r_min, r_max]. An area with no images left gets "no images" back and the LLM
is asked again (up to max_retries); then the step falls back to a random area (logged as fallback).

The world is the e12 mission world (stack revisit_next: a cell shows its acquisitions in date order, one more per visit). The offers
are up to n_offers cells drawn uniformly without replacement from the cells within the radius whose stack is not used up, each at its
next acquisition. The eyes are the e14 walker's (two eyes, top-4, w_glance 1, w_grid 1, w_g 1, w_e 0), grown from random weights and
trained on each tile taken. The choice is argmax of interest (Moe 2026-12-11), not the softmax of the other walkers.

Hand-set here (premises): the personas' prompts, the feedback (mean interest over the area's offers: z-scored against the running
norms, so 0 = as interesting as the areas offered so far), the LLM's temperature, n_offers, the radius clamp, argmax, the length.

Writes runs/landsat1/<name>_<persona>_s<seed>/: config.yaml, meta.json, steps.parquet, candidates.parquet (every offer: key, cell,
lat, lon, raw and z signals, interest, chosen, and its pixel quirks, measured but never shown), llm.jsonl (every prompt and reply).
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from agent.walk import RNG_STREAMS, ROOT, git_hash

RUNS = ROOT / "runs" / "landsat1"
EARTH_R_KM = 6371.0088

PERSONAS = {
    "curator": "You are an artist-curator looking to find the most artistically-interesting combination of images of Earth via Landsat-1 data.",
    "geographer": "You are a geographer looking to find the most geographically-interesting combination of images of Earth via Landsat-1 data.",
    # the brief's third prompt begins "You are a geographer"; read as a typo for the media archaeologist (fixed 2026-12-11, reported to Moe)
    "media_archaeologist": "You are a media archaeologist looking to find the most mediaarchaeologically-interesting combination of images of the Landsat-1 data.",
    "neutral": "You choose where on Earth to look next in Landsat-1 data.",
}

TASK = """A wanderer, an algorithm with two small neural networks for eyes, moves through the archive of Landsat 1 (July 1972 to January 1978).
Each step you choose an area: a centre (latitude, longitude) and a radius in km ({r_min:g} to {r_max:g}). The wanderer is shown up to {n} images
of 10 km cells from that area and keeps the one most novel to it; it learns from what it keeps, so what it has seen often becomes familiar.
You are told how novel the area was to the wanderer: 0 means as novel as the areas offered so far, positive more novel, negative less.
You may stay near where the wanderer is or move it anywhere on Earth. Not every place was imaged; an area without images is reported.{seeing}

{history}
The wanderer is now at {pos}. This is step {step} of {steps}.

Reply only with JSON: {reply_format}"""

# llm_task: world (Moe 2026-12-11: "I would like Gemma to want to select new locations ... interesting images that cover the planet"):
# the aim is stated, the radius is fixed (no number to anchor on), the LLM names a place, and it sees a map of the archive with its areas
TASK_WORLD = """You are steering a wanderer through the archive of Landsat 1, the first civilian Earth-observation satellite (July 1972 to January 1978).
The wanderer is an algorithm with two small neural networks for eyes. Each step you send it to an area anywhere on Earth: a circle of {radius:g} km
around a centre you choose. It is shown up to {n} images of 10 km cells from that area and keeps the one most novel to it; it learns from what it keeps.

Your aim: together you are building a collection of images that covers the whole planet. Look for places and kinds of images you have not yet
collected: other continents, other climates, other kinds of surface. Each step should go somewhere new, usually far from every area you have
chosen before. Going back close to an earlier area wastes a step.

The first attached image is a map of the archive: grey dots are where Landsat 1 took pictures, red circles are the areas you have already chosen,
the newest in yellow. Grey regions without red circles are unexplored. Areas without grey dots have no images.
The second attached image shows the last images the wanderer kept, as it saw them (false colour: near infrared as red, red as green, green as
blue), each labelled with its step; the newest is outlined in white. At step 1 it shows the image where the wanderer starts.
After each step you are told how novel the area was to the wanderer: 0 means as novel as the areas offered so far, positive more novel, negative
less. Low novelty means the wanderer is bored there: go somewhere very different.

{history}
The wanderer is now at {pos}. This is step {step} of {steps}.

Reply only with JSON: {{"seen": "<what you see in the newest image, one sentence>", "place": "<the name of the place you choose>", "lat": <number>, "lon": <number>, "reason": "<one sentence>"}}"""

REPLY_BLIND = '{"lat": <number>, "lon": <number>, "radius_km": <number>, "reason": "<one sentence>"}'
REPLY_SEEING = '{"seen": "<what you see in the newest image, one sentence>", "lat": <number>, "lon": <number>, "radius_km": <number>, "reason": "<one sentence>"}'
SEEING = ("\nThe attached image shows the last images the wanderer kept, as it saw them (false colour: near infrared as red, red as green, "
          "green as blue), each labelled with its step; the newest is outlined in white. At step 1 it shows the image where the wanderer starts.")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def ollama(model: str, system: str, prompt: str, seed: int, temperature: float, url: str, keep_alive=0, images: list[str] | None = None) -> str:
    # keep_alive 0: the model leaves memory after each reply (4.7 GB on the Mac); reloading costs a few seconds a step
    body = json.dumps({"model": model, "system": system, "prompt": prompt, "format": "json", "stream": False, "keep_alive": keep_alive,
                       **({"images": images} if images else {}),
                       "options": {"seed": int(seed), "temperature": float(temperature)}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["response"]


def parse_area(text: str, r_min: float, r_max: float) -> dict | None:
    """The LLM's JSON reply -> {lat, lon, radius_km, reason}, radius clamped; None if it cannot be read as an area."""
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    try:
        la, lo, r = float(d["lat"]), float(d["lon"]), float(d.get("radius_km", r_min))
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(la) and np.isfinite(lo) and np.isfinite(r)) or abs(la) > 90:
        return None
    lo = (lo + 180.0) % 360.0 - 180.0
    return {"lat": la, "lon": lo, "radius_req": r, "radius_km": float(np.clip(r, r_min, r_max)), "reason": str(d.get("reason", ""))[:500],
            "seen": str(d.get("seen", ""))[:500], "place": str(d.get("place", ""))[:200]}


_MAP_BG: dict = {}


def world_map(world, areas: list[dict], radius_km: float, w: int = 1024) -> bytes:
    """The archive as a map (plate carree): grey where Landsat 1 has a cell, red circles for the areas chosen so far, the newest in yellow. JPEG."""
    import io

    from PIL import Image, ImageDraw

    h = w // 2
    if w not in _MAP_BG:
        x = np.clip(((world.lon + 180) / 360 * w).astype(int), 0, w - 1)
        y = np.clip(((90 - world.lat) / 180 * h).astype(int), 0, h - 1)
        cnt = np.zeros((h, w))
        np.add.at(cnt, (y, x), 1)
        g = np.where(cnt > 0, 110, 0).astype(np.uint8)
        _MAP_BG[w] = np.stack([g, g, g], -1)
    im = Image.fromarray(_MAP_BG[w].copy())
    d = ImageDraw.Draw(im)
    for i, a in enumerate(areas):
        cx, cy = (a["lon"] + 180) / 360 * w, (90 - a["lat"]) / 180 * h
        ry = radius_km / 111.2 / 180 * h
        rx = ry / max(np.cos(np.radians(a["lat"])), 0.2)
        d.ellipse([cx - rx - 2, cy - ry - 2, cx + rx + 2, cy + ry + 2], outline=(255, 220, 0) if i == len(areas) - 1 else (230, 40, 40), width=2)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


def seen_sheet(store, kept: list[tuple[str, int]], px: int = 256) -> bytes:
    """What the LLM is shown: the last images the wanderer kept, labelled, in a grid of up to 3 x 3 (the newest last, outlined); JPEG."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    n = len(kept)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    lab = 22
    im = Image.new("RGB", (cols * px + (cols + 1) * 4, rows * (px + lab) + (rows + 1) * 4), (0, 0, 0))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except OSError:
        f = ImageFont.load_default()
    for i, (label, key) in enumerate(kept):
        x, y = 4 + (i % cols) * (px + 4), 4 + (i // cols) * (px + lab + 4)
        im.paste(Image.fromarray(store.get_lowres(int(key))).resize((px, px)), (x, y + lab))
        d.text((x + 2, y + 2), label, fill=(255, 255, 255), font=f)
        if i == n - 1:
            d.rectangle([x - 3, y + lab - 3, x + px + 2, y + lab + px + 2], outline=(255, 255, 255), width=3)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


class _Pass:
    """A stand-in for the eyes' running norms while scoring a chunk: returns the raw values and updates nothing."""

    def __call__(self, v):
        return v


def score_chunked(te, step: int, x: torch.Tensor, keys: list[int], chunk: int) -> dict:
    """TwoEye.score over all offers, computed in chunks (scoring 1,000 offers at once took 12 GB on the Mac, 2026-12-11), with the
    running norms applied once to the whole set, as one call would: the same z, interest and crop log as te.score(step, x, keys)."""
    if len(keys) <= chunk:
        return te.score(step, x, keys, set(te.tiles), True)
    empty = te.mem_crop is None
    norms, long = te.norms, te.long
    te.norms, te.long = {k: _Pass() for k in norms}, {k: _Pass() for k in long}
    parts, crops = [], []
    try:
        for i in range(0, len(keys), chunk):
            parts.append(te.score(step, x[i : i + chunk], keys[i : i + chunk], set(te.tiles), True))
            crops.append(te._last_crops)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    finally:
        te.norms, te.long = norms, long
    cat = lambda f: np.concatenate([f(p) for p in parts])  # noqa: E731
    raw = {k: cat(lambda p: p["raw"][k]) for k in parts[0]["raw"]}
    n_v1 = cat(lambda p: p["n_v1"])
    npy = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
    f32 = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    z = {k: (npy(norms[k](f32(v))) if (k in ("g", "e") or not empty) else np.zeros(len(keys))) for k, v in raw.items()}
    z_v1 = npy(norms["v1"](f32(n_v1))) if not empty else np.zeros(len(keys))
    lz = {k: (long[k](v) if (k in ("g", "e") or not empty) else np.zeros(len(keys))) for k, v in raw.items()}
    contrib = {k: te.w[k] * z[k] for k in raw}
    te._last_crops = pd.concat(crops, ignore_index=True)
    enc = {k: torch.cat([p["enc"][k] for p in parts]) for k in parts[0]["enc"]}
    return {"raw": raw, "z": z, "contrib": contrib, "I": sum(contrib.values()), "I_long": sum(te.w[k] * lz[k] for k in raw), "n_v1": n_v1, "n_v1_z": z_v1,
            "e_max": cat(lambda p: p["e_max"]), "e_glance": cat(lambda p: p["e_glance"]), "n_crop": torch.cat([p["n_crop"] for p in parts]),
            "rank": torch.cat([p["rank"] for p in parts]), "enc": enc}


def run(cfg: dict, persona: str, name: str) -> Path:
    from agent.eyes import TwoEye
    from data.cache_cap import enforce
    from data.landsat1_store import Landsat1TileStore, image_key, split_key
    from data.tile_store import World

    assert persona in (*PERSONAS, "random"), persona
    seed, steps, n_off = int(cfg["seed"]), int(cfg["steps"]), int(cfg["n_offers"])
    r_min, r_max = float(cfg["radius_min_km"]), float(cfg["radius_max_km"])
    dev = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = RUNS / f"{name}_{persona}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("steps.parquet", "candidates.parquet", "llm.jsonl", "final.pt"):
        (out / f).unlink(missing_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "persona": persona}, sort_keys=False))

    store = Landsat1TileStore(workers=int(cfg["fetch_workers"]), mem_low=int(cfg.get("mem_tiles", 3000)))
    world = World(store, None, "landsat1")
    lat, lon, gcell = world.lat, world.lon, store.idx.grid_cell.to_numpy()
    t = world.nearest(float(cfg["start_lat"]), float(cfg["start_lon"]))  # 479U_839L, the archive's first scene

    # the eyes' streams as agent/walk.py (rng_mode split), so seed s grows the same initial eyes as e14 seed s; two streams appended
    ss = np.random.SeedSequence(seed).spawn(len(RNG_STREAMS) + 2)
    sd = dict(zip(RNG_STREAMS, ss[: len(RNG_STREAMS)]))
    r_offer, r_area = np.random.default_rng(sd["offers"]), np.random.default_rng(ss[len(RNG_STREAMS)])
    r_choice = np.random.default_rng(sd["choice"])  # draws only under choice: uniform
    uniform = cfg.get("choice", "argmax") == "uniform"
    assert cfg.get("choice", "argmax") in ("argmax", "uniform"), cfg.get("choice")
    torch.manual_seed(int(sd["init"].generate_state(1)[0]))
    gen, gen_replay = (torch.Generator(device=dev).manual_seed(int(sd[k].generate_state(1)[0])) for k in ("crops", "replay"))
    te = TwoEye(cfg, dev)

    meta = {"run_id": out.name, "experiment": "e17_llm", "persona": persona, "system_prompt": PERSONAS.get(persona), "seed": seed, "git": git_hash(),
            "device": dev, "torch": torch.__version__, "llm": None if persona == "random" else cfg["llm_model"], "llm_temperature": cfg["llm_temperature"],
            "n_offers": n_off, "r_min": r_min, "r_max": r_max, "choice": cfg.get("choice", "argmax"), "start_tile": int(t), "start_cell": str(gcell[t]),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "eye": {"w": te.w, "novelty_topk": te.k_top}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    visits: dict[int, int] = {}
    steps_log, cand_log, history = [], [], []
    world_task = cfg.get("llm_task", "area") == "world"  # Moe 2026-12-11: the aim to cover the planet, a fixed radius, a map
    r_fixed = float(cfg["area_radius_km"]) if cfg.get("area_radius_km") else None
    assert not world_task or (r_fixed and int(cfg.get("llm_images", 0))), "llm_task world needs area_radius_km and llm_images"
    n_img = int(cfg.get("llm_images", 0))  # 0: the LLM is blind (the Mistral walks); k: it sees the last k images the wanderer kept
    kept: list[tuple[str, int]] = [("start", int(image_key(t, 0)))]
    if n_img or world_task:
        (out / "seen").mkdir(exist_ok=True)
    llm_file = open(out / "llm.jsonl", "a")
    t0 = time.time()

    def area_cells(la: float, lo: float, r: float) -> np.ndarray:
        ind = world.tree.query_radius(np.radians([[la, lo]]), r=r / EARTH_R_KM)[0]
        c = world.pool[ind]
        return np.array([x for x in c if visits.get(int(x), 0) < store.stack_len(int(x))], np.int64)

    def hist_text() -> str:
        if not history:
            return "No areas chosen yet."
        lines = ["Your areas so far (most recent last):"]
        for h in history[-int(cfg.get("history_len", 15)):]:
            if h["n"] == 0:
                lines.append(f"- step {h['step']}: {h.get('place') or 'centre'} ({h['lat']:.2f}, {h['lon']:.2f}), radius {h['r']:.0f} km: no images.")
            else:
                lines.append(f"- step {h['step']}: {h.get('place') or 'centre'} ({h['lat']:.2f}, {h['lon']:.2f}), radius {h['r']:.0f} km, {h['n']} images, area novelty {h['nov']:+.2f}; "
                             f"kept the image at ({h['tlat']:.2f}, {h['tlon']:.2f}), {h['date']}.")
        return "\n".join(lines)

    def random_area() -> dict:
        c = int(world.pool[r_area.integers(len(world.pool))])
        r = r_fixed or float(np.exp(r_area.uniform(np.log(r_min), np.log(r_max))))  # the random picker uses the fixed radius too, when there is one
        return {"lat": float(lat[c]), "lon": float(lon[c]), "radius_req": r, "radius_km": r, "reason": ""}

    for step in range(steps):
        ts = time.time()
        # -- area selection ------------------------------------------------------------
        fallback, attempts, n_parse_fail, n_empty = False, 0, 0, 0
        while True:
            if persona == "random":
                area = random_area()
            else:
                pos = f"({lat[t]:.2f}, {lon[t]:.2f})"
                if world_task:
                    prompt = TASK_WORLD.format(radius=r_fixed, n=n_off, history=hist_text(), pos=pos, step=step + 1, steps=steps)
                else:
                    prompt = TASK.format(r_min=r_min, r_max=r_max, n=n_off, history=hist_text(), pos=pos, step=step + 1, steps=steps,
                                         seeing=SEEING if n_img else "", reply_format=REPLY_SEEING if n_img else REPLY_BLIND)
                imgs = []
                if world_task:  # the map of the archive with the areas chosen so far, the newest in yellow; saved beside the run
                    mp = world_map(world, [h for h in history], r_fixed)
                    (out / "seen" / f"map_{step + 1:02d}.jpg").write_bytes(mp)
                    imgs.append(base64.b64encode(mp).decode())
                if n_img:  # the LLM sees the last n_img images the wanderer kept (the start image at step 1); saved beside the run
                    jpg = seen_sheet(store, kept[-n_img:])
                    (out / "seen" / f"step_{step + 1:02d}.jpg").write_bytes(jpg)
                    imgs.append(base64.b64encode(jpg).decode())
                tl = time.time()
                reply = ollama(cfg["llm_model"], PERSONAS[persona], prompt, seed * 100_000 + step * 100 + attempts, float(cfg["llm_temperature"]), cfg["llm_url"],
                               cfg.get("llm_keep_alive", 0), imgs)
                area = parse_area(reply, r_min, r_max)
                if area is not None and r_fixed:  # llm_task world: the radius is not the LLM's to choose
                    area.update(radius_req=r_fixed, radius_km=r_fixed)
                llm_file.write(json.dumps({"step": step, "attempt": attempts, "prompt": prompt, "reply": reply, "parsed": area, "sec": time.time() - tl}) + "\n")
                llm_file.flush()
            attempts += 1
            if area is None:
                n_parse_fail += 1
            else:
                cells = area_cells(area["lat"], area["lon"], area["radius_km"])
                if len(cells):
                    break
                n_empty += 1
                if persona != "random":
                    history.append({"step": step + 1, "lat": area["lat"], "lon": area["lon"], "r": area["radius_km"], "n": 0, "place": area.get("place", "")})
            if persona != "random" and attempts >= int(cfg["max_retries"]):
                area, fallback = random_area(), True
                cells = area_cells(area["lat"], area["lon"], area["radius_km"])
                while not len(cells):
                    area = random_area()
                    cells = area_cells(area["lat"], area["lon"], area["radius_km"])
                break
        # -- the offers: up to n_offers cells of the area, each at its next acquisition -----------------
        pick = np.sort(r_offer.choice(cells, min(n_off, len(cells)), replace=False))
        keys = [int(image_key(int(c), visits.get(int(c), 0))) for c in pick]
        arrs, dropped, fst = store.get_many(keys, timeout=float(cfg["fetch_timeout"]))
        keys = [k for k in keys if k in arrs]
        assert keys, f"step {step}: no offer could be fetched"
        x = torch.from_numpy(np.stack([arrs[k] for k in keys])).to(dev)
        cl = split_key(np.array(keys, np.int64))[0].astype(np.int64)
        tf = time.time() - ts
        # -- score and choose (argmax) --------------------------------------------------
        sc = score_chunked(te, step, x, keys, int(cfg.get("score_chunk", 125)))
        I = sc["I"]
        # choice: argmax (the curious wanderer) | uniform (the Null, Moe 2026-12-11: one of the offers at random; its eyes still score, train and
        # remember, and its area novelty is what the LLM is told, as for the compass Null of e12)
        j = int(r_choice.integers(len(keys))) if uniform else int(np.argmax(I))
        k_j, c_j = keys[j], int(cl[j])
        rec = {"step": step, **te.log_choice(j, sc)}
        tr = te.train(step, x[j : j + 1], sc["n_crop"][j], gen, gen_replay)
        te.remember(k_j, x[j : j + 1])
        visits[c_j] = visits.get(c_j, 0) + 1
        # -- log ---------------------------------------------------------------------------
        q = store.quirks(keys).set_index("tile_idx")
        acq = store.acquisitions(keys).set_index("tile_idx")
        date = str(pd.Timestamp(acq.timestamp[k_j]).date())
        nov = float(np.mean(I))
        rec.update(persona=persona, area_lat=area["lat"], area_lon=area["lon"], area_r_km=area["radius_km"], area_r_req=area["radius_req"], reason=area["reason"], seen=area.get("seen", ""), place=area.get("place", ""),
                   fallback=fallback, llm_attempts=attempts, n_parse_fail=n_parse_fail, n_empty=n_empty, n_area_cells=len(cells), n_offers=len(keys),
                   n_dropped=len(dropped), area_novelty=nov, tile_idx=k_j, cell=c_j, grid_cell=str(gcell[c_j]), lat=float(lat[c_j]), lon=float(lon[c_j]),
                   date=date, acq_rank=int(split_key(k_j)[1]), I=float(I[j]), I_rank=int((I > I[j]).sum()) + 1, choice=cfg.get("choice", "argmax"), revisit=visits[c_j] > 1,
                   dist_km=float(haversine_km(lat[t], lon[t], lat[c_j], lon[c_j])), area_dist_km=float(haversine_km(lat[t], lon[t], area["lat"], area["lon"])),
                   **{f"tr_{a}": b for a, b in tr.items()}, fetch_sec=tf, sec=time.time() - ts, **{f"q_{c}": q.loc[k_j, c] for c in q.columns if c not in ("grid_cell",) and k_j in q.index})
        steps_log.append(rec)
        cand_log.append(pd.DataFrame({"step": step, "tile_idx": keys, "cell": cl, "lat": lat[cl], "lon": lon[cl],
                                      "d_centre_km": haversine_km(area["lat"], area["lon"], lat[cl], lon[cl]),
                                      **{f"n_{a}": sc["raw"][a] for a in ("glance", "grid")}, "g": sc["raw"]["g"], "e": sc["raw"]["e"],
                                      **{f"z_{a}": sc["z"][a] for a in ("glance", "grid", "g")}, "I": I, "chosen": np.arange(len(keys)) == j,
                                      "date": acq.timestamp.reindex(keys).astype(str).str[:10].to_numpy(), "night": acq.night.reindex(keys).to_numpy()})
                        .join(q.drop(columns=[c for c in ("grid_cell", "cell", "scene", "timestamp", "night") if c in q.columns]), on="tile_idx"))
        if persona != "random":
            history.append({"step": step + 1, "lat": area["lat"], "lon": area["lon"], "r": area["radius_km"], "n": len(keys), "nov": nov, "place": area.get("place", ""),
                            "tlat": float(lat[c_j]), "tlon": float(lon[c_j]), "date": date})
        t = c_j
        kept.append((f"step {step + 1}", k_j))
        cap = enforce(float(cfg["cache_cap_gb"]))
        print(f"[{out.name}] step {step + 1}/{steps}  {time.time() - t0:.0f}s  area ({area['lat']:.1f}, {area['lon']:.1f}) r {area['radius_km']:.0f} km"
              f"{' FALLBACK' if fallback else ''}  offers {len(keys)}  nov {nov:+.2f}  took {gcell[c_j]} {date}  fetch {tf:.0f}s  cache {cap.get('gb_after', cap['gb'])} GB", flush=True)
        pd.DataFrame(steps_log).to_parquet(out / "steps.parquet")
        if step % 10 == 9 or step == steps - 1:
            pd.concat(cand_log, ignore_index=True).to_parquet(out / "candidates.parquet")

    llm_file.close()
    torch.save({**te.state(), "step": steps}, out / "final.pt")
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=time.time() - t0, store=store.summary(), unique_tiles=len(set(te.tiles)))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--persona", required=True, choices=(*PERSONAS, "random"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--n-offers", type=int)
    ap.add_argument("--name")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k, v in (("seed", a.seed), ("steps", a.steps), ("n_offers", a.n_offers)):
        if v is not None:
            cfg[k] = v
    run(cfg, a.persona, a.name or Path(a.config).stem)


if __name__ == "__main__":
    main()
