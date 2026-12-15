"""The 4K walk with offers (walk_4k_offers.py), floating in space: the whole plane (the pass, the walker's tile, the offers) turns
slowly about the walker's tile and is seen at a tilt in perspective. The walker's tile grows out of its pass to x2 (whole-pixel blocks); the
offers at x1, on a ring at their true bearing (distance not to scale). The offers fade in, the unchosen fade, the view travels to the
chosen tile while it grows to x2 and the old one shrinks back into its pass, then the chosen tile's pass fades in. A chosen tile of
the same pass: the pass stays where it is, the view travels 1:1 to the tile's true place and the tile glides there from its slot.
--ghost g: while the offers are shown, each offer's own pass is laid in very transparent (opacity g, undimmed), placed so the offer's
tile sits on its slot in it; the passes overlap. An offer from the walker's current pass gets no ghost (its pass is already there).
Each ghost also turns about its own tile (--ghost_spin deg/s, its own speed and direction), from north-up when the offers
appear; the chosen offer's ghost turns back to north-up during the move and then becomes its pass.

The walker's tile arrives at x1, exactly on its own pixels in its pass, and only then grows to x2 about its place (--grow s),
turning with the plane like the pass; it shrinks back into its pass as the view leaves.
Continuous: nothing cuts. The unchosen offers and their ghosts fade through the pick and the travel; the next offers (and ghosts)
start fading in while the chosen tile's pass comes in. The current pass lies on top of the ghosts at --cur opacity, so it reads
more strongly than the offers' passes, which show through it.

Display only: the plane is resampled (bilinear) by the rotation and the perspective, so pixels are no longer the archive's 1:1.
Tiles are enlarged x4 by whole pixels before the warp, so their scan lines and pixel blocks stay crisp. Warps run on the GPU (MPS).

    python film/sketches/walk_4k_space.py runs/landsat1/e14_l1_two_top4_mixed_s0 --steps 100-149 --seconds 20

Writes film/renders/walk_4k/<run>/walk_4k_space_s<first>-<last>[_<seconds>s].mp4.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.landsat1_store import Landsat1ClockStore, Landsat1TileStore, render  # noqa: E402
from film.sketches import renders  # noqa: E402
from film.sketches.novelty_fade import Writer  # noqa: E402
from film.sketches.options_pick import ease  # noqa: E402
from film.sketches.options_view import parse_steps  # noqa: E402
from film.sketches.still_4k import one_view, read_scene  # noqa: E402
from film.sketches.walk_4k import H4, N, W4  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
UP = 4  # tiles enlarged by whole pixels before the warp


class Full(Exception):
    pass


def T(x: float, y: float) -> np.ndarray:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def Rot(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])


def S(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


class Camera:
    """Plane coordinates (scene px, origin at the pivot) -> screen: spin in the plane, tilt about the screen's x axis, perspective."""

    def __init__(self, tilt_deg: float, fov_deg: float) -> None:
        self.f = (W4 / 2) / math.tan(math.radians(fov_deg) / 2)
        t = math.radians(tilt_deg)
        K = np.array([[self.f, 0, W4 / 2], [0, self.f, H4 / 2], [0, 0, 1]])
        self.P = K @ np.array([[1, 0, 0], [0, math.cos(t), 0], [0, math.sin(t), self.f]]) / self.f

    def G(self, spin_deg: float, pivot: tuple[float, float]) -> np.ndarray:
        """Scene coords (x, y) -> screen, the pivot at the plane's origin."""
        a = math.radians(spin_deg)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        return self.P @ R @ T(-pivot[0], -pivot[1])


class Warper:
    def __init__(self) -> None:
        ys, xs = torch.meshgrid(torch.arange(H4, device=DEV, dtype=torch.float32) + 0.5,
                                torch.arange(W4, device=DEV, dtype=torch.float32) + 0.5, indexing="ij")
        self.grid = torch.stack([xs.reshape(-1), ys.reshape(-1), torch.ones(H4 * W4, device=DEV)])  # [3, H*W]

    def __call__(self, src: torch.Tensor, H: np.ndarray) -> torch.Tensor:
        """src [4, h, w] (rgb premultiplied, alpha) -> [4, H4, W4]; H maps src pixel coords -> screen."""
        if src.dtype == torch.uint8:
            src = src.float() / 255.0
        Hi = torch.tensor(np.linalg.inv(H), device=DEV, dtype=torch.float32)
        p = Hi @ self.grid
        u, v = p[0] / p[2], p[1] / p[2]
        h, w = src.shape[1:]
        g = torch.stack([2 * u / w - 1, 2 * v / h - 1], -1).reshape(1, H4, W4, 2)
        return F.grid_sample(src[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def rgba(a: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a)).to(DEV).permute(2, 0, 1).float() / 255.0
    return torch.cat([t, torch.ones_like(t[:1])])


def tile_src(tile: np.ndarray, edge: int) -> torch.Tensor:
    t = np.zeros((N + 2 * edge, N + 2 * edge, 3), np.uint8)
    t[edge:N + edge, edge:N + edge] = tile
    return rgba(t.repeat(UP, 0).repeat(UP, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", nargs="+", default=["100-149"])
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0: the whole stretch)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--radius", type=int, default=480, help="scene px from the tile's centre to an offer's centre")
    ap.add_argument("--edge", type=int, default=0, help="black edge around an offer, px (0: none)")
    ap.add_argument("--dim", type=float, default=0.5, help="brightness of the walker's pass")
    ap.add_argument("--cur", type=float, default=0.75, help="opacity of the walker's pass over the ghosts")
    ap.add_argument("--big", type=float, default=2.0, help="the walker's tile, x")
    ap.add_argument("--ghost", type=float, default=0.15, help="opacity of each offer's own pass (0: none)")
    ap.add_argument("--ghost_spin", type=float, default=4.0, help="deg/s each ghost turns about its tile (x1, x1.5, x2; alternating)")
    ap.add_argument("--spin", type=float, default=2.0, help="degrees per second, in the plane")
    ap.add_argument("--tilt", type=float, default=28.0, help="degrees the plane leans away (top recedes)")
    ap.add_argument("--fov", type=float, default=50.0, help="horizontal field of view, degrees")
    ap.add_argument("--arrive", type=float, default=0.5, help="s on the first tile before its offers")
    ap.add_argument("--offers_in", type=float, default=2.0, help="s for the offers to fade in (begins as the last pass comes in)")
    ap.add_argument("--look", type=float, default=0.9, help="s with all offers shown")
    ap.add_argument("--pick", type=float, default=0.4, help="s from the pick to the start of the travel")
    ap.add_argument("--move", type=float, default=1.0, help="s for the view to travel to the chosen tile")
    ap.add_argument("--grow", type=float, default=1.0, help="s for the walker's tile to grow out of its pass")
    ap.add_argument("--pass_in", type=float, default=0.8, help="s for the chosen tile's pass to come in")
    a = ap.parse_args()

    steps = parse_steps(a.steps)
    cfg = yaml.safe_load((a.run / "config.yaml").read_text())
    clock = bool(cfg.get("world_clock")) or (a.run / "walk.json").exists()
    st = Landsat1ClockStore() if clock else Landsat1TileStore()
    s = pd.read_parquet(a.run / "steps.parquet").set_index("step")
    c = pd.read_parquet(a.run / "candidates.parquet", columns=["step", "kind", "bearing", "image_key", "chosen"],
                        filters=[("step", "in", steps[1:])])
    if a.seconds:  # only the steps that fit
        per = a.offers_in - a.pass_in + a.look + a.pick + a.move + a.pass_in
        steps = steps[:int(a.seconds / per) + 3]
        c = c[c.step.isin(steps)]
    keys = sorted(set(int(k) for k in c.image_key) | {int(s.loc[k, "image_key"]) for k in steps})
    st.fetch_all(keys, desc="tiles")
    views = {k: render(st.bands(k), out_px=N) for k in keys}  # the one view at 178 px
    tiles = {k: tile_src(v, a.edge) for k, v in views.items()}  # x4 blocks, with the offers' black rim
    plain = {k: tile_src(v, 0) for k, v in views.items()}  # the walker's tile: no rim

    passes: dict[str, torch.Tensor] = {}  # scene -> [4, h, w] uint8 on the GPU: the one view, alpha = inside the footprint (not fill)
    pool = ThreadPoolExecutor(8)

    def scene_rgba(sid: str, sun: float) -> np.ndarray:
        v = one_view(read_scene(st, sid), sun)
        ok = np.isfinite(v).all(-1)
        return np.concatenate([np.nan_to_num(v).round().astype(np.uint8), (ok * 255).astype(np.uint8)[..., None]], -1)

    def need(keys_) -> None:
        """Load the passes of these image keys (in parallel), keep at most 24 scenes."""
        todo, used = {}, []
        for k in keys_:
            sid_, _, _, sun = st._resolve(int(k))
            used.append(sid_)
            if sid_ not in passes and sid_ not in todo:
                todo[sid_] = float(sun)
        for sid_, arr in zip(todo, pool.map(lambda kv: scene_rgba(*kv), todo.items())):
            passes[sid_] = torch.from_numpy(arr).to(DEV).permute(2, 0, 1).contiguous()
        for sid_ in dict.fromkeys(used):  # touch every scene asked for, loaded now or before, so none in use is evicted
            passes[sid_] = passes.pop(sid_)
        while len(passes) > 24:
            passes.pop(next(iter(passes)))

    def where(k: int):
        sid_, r0, c0, _ = st._resolve(int(k))
        return sid_, (c0 + N / 2, r0 + N / 2)  # the tile's centre in its scene, (x, y)

    def here(step: int):
        k = int(s.loc[step, "image_key"])
        need([k])
        return (*where(k), k)

    cam, warp = Camera(a.tilt, a.fov), Warper()
    n = {k: max(int(round(getattr(a, k) * a.fps)), 1) for k in ("arrive", "offers_in", "look", "pick", "move", "pass_in", "grow")}
    tag = f"_{a.seconds:g}s" if a.seconds else ""
    tag += f"_ghost{a.ghost:g}" if a.ghost > 0 else ""
    out = renders("walk_4k", a.run) / f"walk_4k_space_s{steps[0]}-{steps[-1]}{tag}.mp4"
    w = Writer(out, (W4, H4), a.fps, a.crf)
    cap = int(a.seconds * a.fps) if a.seconds else 10**9
    fno = [0]

    def emit(layers) -> None:
        """Composited in order over black. ('pass', [(sid, pivot, weight)]): the walker's pass (two blended linearly in a crossing),
        dimmed, at --cur opacity; (src, (pivot, M), alpha): a tile or a ghost, src px -> scene coords by M."""
        spin = a.spin * fno[0] / a.fps
        img = torch.zeros(3, H4, W4, device=DEV)
        for L in layers:
            if L[0] == "pass":
                rgb, al = torch.zeros(3, H4, W4, device=DEV), torch.zeros(1, H4, W4, device=DEV)
                for sid_, piv, wt in L[1]:
                    if wt > 0:
                        o = warp(passes[sid_], cam.G(spin, piv))
                        rgb += o[:3] * wt
                        al += o[3:] * wt
                img = img * (1 - al * a.cur) + rgb * (a.dim * a.cur)
                continue
            src, (piv, M), al = L
            if al <= 0:
                continue
            o = warp(src, cam.G(spin, piv) @ M)
            img = img * (1 - o[3:] * al) + o[:3] * al
        w.put((img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
        fno[0] += 1
        if fno[0] >= cap:
            raise Full

    def tile(k, pos, scale, al, pivot, rim=False):
        src = tiles[k] if rim else plain[k]
        m = src.shape[1]
        return (src, (pivot, T(*pos) @ S(scale / UP) @ T(-m / 2, -m / 2)), al)

    def ghost(gsid, tk, pos, al, pivot, ang=0.0):  # an offer's own pass, its tile on the slot at pos, turned ang about it
        return (passes[gsid], (pivot, T(*pos) @ Rot(ang) @ T(-tk[0], -tk[1])), al * a.ghost)

    def lerp(p, q, e):
        return (p[0] + (q[0] - p[0]) * e, p[1] + (q[1] - p[1]) * e)

    class Ring:
        """The offers of the tile at steps[i] (the candidates of steps[i + 1]), around ctr in scene sid's coords."""

        def __init__(self, i: int, sid_: str, ctr_) -> None:
            o = c[c.step == steps[i + 1]]
            self.sid, self.ctr, self.items, self.gh, self.t0 = sid_, ctr_, [], [], fno[0]
            for r in o[o.kind == "compass"].itertuples():
                b = math.radians(float(r.bearing))
                pos = (ctr_[0] + a.radius * math.sin(b), ctr_[1] - a.radius * math.cos(b))
                self.items.append((int(r.image_key), pos, bool(r.chosen)))
                gsid, tk = where(int(r.image_key))
                if a.ghost > 0 and gsid != sid_:
                    j = len(self.gh)
                    self.gh.append((gsid, tk, pos, bool(r.chosen), a.ghost_spin * (1 + 0.5 * (j % 3)) * (-1) ** j))
            self.ch = o[o.chosen].iloc[0]
            self.slot = next((pos for k, pos, ch in self.items if ch), None)
            need([r.image_key for r in o.itertuples()] if a.ghost > 0 else [self.ch.image_key])

        def ang(self, rate):
            return rate * (fno[0] - self.t0) / a.fps

        def ghosts(self, al_un, al_ch, pivot, settle=0.0):  # settle: how far the chosen ghost has turned back to north-up
            return [ghost(g, tk, pos, al_ch if ch else al_un, pivot, self.ang(rate) * ((1 - settle) if ch else 1))
                    for g, tk, pos, ch, rate in self.gh if (al_ch if ch else al_un) > 0]

        def tiles(self, al_un, al_ch, pivot, rim_ch=1.0, skip_ch=False):
            out_ = [tile(k, pos, 1.0, (al_ch * rim_ch) if ch else al_un, pivot, rim=True) for k, pos, ch in self.items
                    if not (ch and skip_ch)]
            if rim_ch < 1 and not skip_ch:  # the chosen offer's rim fades: its rimless tile on top
                out_ += [tile(k, pos, 1.0, al_ch, pivot) for k, pos, ch in self.items if ch]
            return out_

    born = [0]  # frame the walker's tile landed in its pass

    def gs() -> float:  # the walker's tile's scale now: x1 on landing, growing to x(big)
        return 1 + (a.big - 1) * ease((fno[0] - born[0]) / n["grow"])

    sid, ctr, key = here(steps[0])
    try:
        for _ in range(n["arrive"]):
            emit([("pass", [(sid, ctr, 1.0)]), tile(key, ctr, gs(), 1.0, ctr)])
        R = Ring(0, sid, ctr) if len(steps) > 1 else None
        faded = 0  # frames of R's fade-in already shown
        for i in range(len(steps) - 1):
            nsid, nctr, nkey = here(steps[i + 1])
            for f in range(faded, n["offers_in"]):  # the rest of the offers' fade-in
                e = ease((f + 1) / n["offers_in"])
                emit([*R.ghosts(e, e, ctr), ("pass", [(sid, ctr, 1.0)]), tile(key, ctr, gs(), 1.0, ctr), *R.tiles(e, e, ctr)])
            for _ in range(n["look"]):
                emit([*R.ghosts(1, 1, ctr), ("pass", [(sid, ctr, 1.0)]), tile(key, ctr, gs(), 1.0, ctr), *R.tiles(1, 1, ctr)])
            ch, same = R.ch, R.ch.kind == "compass" and nsid == sid
            tot, s0 = n["pick"] + n["move"], gs()
            for f in range(tot):  # the pick and the travel: the unchosen fade throughout, the view moves after the pick
                fu = 1 - ease((f + 1) / tot)
                em = ease(max(f + 1 - n["pick"], 0) / n["move"])
                rim = 1 - ease(min((f + 1) / n["pick"], 1.0))
                if ch.kind != "compass":  # time: nothing travels
                    emit([*R.ghosts(fu, fu, ctr), ("pass", [(sid, ctr, 1.0)]), tile(key, ctr, s0, 1.0, ctr), *R.tiles(fu, fu, ctr)])
                    continue
                dest = nctr if same else R.slot  # where the view goes, in the current pass's coords
                piv = lerp(ctr, dest, em)
                pos = lerp(R.slot, dest, em)  # same pass: the tile glides from its slot to its true place
                emit([*R.ghosts(fu, 1.0, piv, settle=em), ("pass", [(sid, piv, 1.0)]),
                      tile(key, ctr, s0 + (1 - s0) * em, 1.0, piv), *R.tiles(fu, 0.0, piv, skip_ch=True),
                      *(R.tiles(0, 1, piv, rim_ch=rim) if em == 0 else []),
                      *([] if em == 0 else [tile(nkey, pos, 1.0, 1.0, piv)])])
            R2 = Ring(i + 1, nsid, nctr) if i + 2 < len(steps) else None  # the next offers begin to fade in now
            for f in range(n["pass_in"]):
                e = ease((f + 1) / n["pass_in"])
                e2 = ease((f + 1) / n["offers_in"])
                nxt_g = R2.ghosts(e2, e2, nctr) if R2 else []
                nxt_t = R2.tiles(e2, e2, nctr) if R2 else []
                if ch.kind != "compass":  # time: the new tile and its pass fade in at the middle
                    emit([*nxt_g, ("pass", [(sid, ctr, 1 - e), (nsid, nctr, e)]), tile(key, ctr, s0, 1 - e, ctr),
                          tile(nkey, nctr, 1.0, e, nctr), *nxt_t])
                elif same:  # the old tile sinks back into the pass, which stays where it is
                    emit([*nxt_g, ("pass", [(sid, nctr, 1.0)]), tile(key, ctr, 1.0, 1 - e, nctr), tile(nkey, nctr, 1.0, 1.0, nctr), *nxt_t])
                else:  # the chosen offer's ghost becomes its pass
                    emit([*nxt_g, *R.ghosts(0, 1 - e, R.slot, settle=1.0), ("pass", [(sid, R.slot, 1 - e), (nsid, nctr, e)]),
                          tile(key, ctr, 1.0, 1 - e, R.slot), tile(nkey, nctr, 1.0, 1.0, nctr), *nxt_t])
            print(f"step {steps[i]} -> {steps[i + 1]} ({len(R.items)} offers, {ch.kind}{', same pass' if same else ''}), {fno[0] / a.fps:.1f} s", flush=True)
            sid, ctr, key, R, faded = nsid, nctr, nkey, R2, n["pass_in"]
            born[0] = fno[0]  # landed: now it grows out of its pass
        for _ in range(n["offers_in"] + n["look"]):
            emit([("pass", [(sid, ctr, 1.0)]), tile(key, ctr, gs(), 1.0, ctr)])
    except Full:
        pass
    w.close()
    print(out, f"{fno[0] / a.fps:.1f} s")


if __name__ == "__main__":
    main()
