"""The thread compass (notes/brief_nineband_build.md, D2.2): offers are the pool tiles whose crops lie nearest, in the walker's own
grid-eye latent space, to the crop that drew its attention. The radius rule in neighbour ranks.

- The pool: a fixed set of pre-downloaded tiles (data/s2l1c_store.py `split`, `fetch --split pool`), disjoint from the base-GAN sample.
- The index: the grid-eye latents of all 16 crops of every pool tile, encoded by the walker's grid network at the last re-index
  (L2-normalised when the walker's novelty is, `normalise_latents`). A tile's distance to a query is its nearest crop's distance.
- The query: the latent of the crop with the highest novelty (rank 0) of the tile the walker chose. query_space `index` (default)
  takes that crop's latent from the index, so query and index are encoded by the same network; `current` takes the latent the eye
  had at the choice (the current network against a stale index).
- The rank: R = rank_min * (rank_max / rank_min) ** u, the radius rule's u (agent/compass.radius with r_min, r_max -> rank_min,
  rank_max): log-linear in rank as the geographic compass is in kilometres. rank_min = 1 is the nearest tile.
- The shell: ranks [R (1 - shell_tol), R (1 + shell_tol)] (shell_tol plays the part of the geographic compass's snap_tol), widened
  symmetrically in rank until it holds n_offers tiles. At R = 1 the offers are the n_offers nearest tiles.
- The offers: n_offers distinct tiles drawn uniformly from the shell (one draw stream, `shell`), never the current tile. Visited
  tiles may be offered again (the geographic compass offers returns too).
- Re-indexing: the eye learns, so the index goes stale; it is rebuilt every reindex_every steps (cadence: Moe's decision, D2.2).
Hand-set here (named in every finding): the pool, the query crop and space, shell_tol, rank_min/rank_max, n_offers, the cadence.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from agent.eyes import N_CROPS, grid_crops


class ThreadIndex:
    def __init__(self, pool: np.ndarray, cfg: dict, dev: str) -> None:
        self.pool = np.asarray(pool, np.int64)
        self.P = len(self.pool)
        self.pos = {int(t): k for k, t in enumerate(self.pool)}  # tile id -> row of the index
        self.dev = dev
        self.unit = bool(cfg.get("normalise_latents", False))
        self.n_offers = int(cfg.get("n_offers", 8))
        self.shell_tol = float(cfg.get("shell_tol", 0.25))
        self.query_space = cfg.get("query_space", "index")
        assert self.query_space in ("index", "current"), self.query_space
        self.Z: torch.Tensor | None = None  # [P, 16, D] float16 on the device
        self.built_at: int | None = None
        self.log: list[dict] = []

    @torch.no_grad()
    def build(self, grid_net, get_batch, step: int, batch: int = 256) -> dict:
        """Encode all 16 crops of every pool tile with the grid network. get_batch(ids) -> uint8 [n, H, W, B] on the device."""
        t0 = time.time()
        t_load = 0.0
        zs = []
        for s in range(0, self.P, batch):
            tl = time.time()
            img = get_batch(self.pool[s : s + batch].tolist())
            t_load += time.time() - tl
            xg = grid_crops(img)
            z = grid_net.encode(xg.flatten(0, 1)).view(len(img), N_CROPS, -1)
            zs.append((F.normalize(z, dim=-1) if self.unit else z).half())
        self.Z = torch.cat(zs)
        if self.dev == "mps":
            torch.mps.synchronize()
        elif self.dev == "cuda":
            torch.cuda.synchronize()
        self.built_at = step
        rec = {"step": step, "P": self.P, "sec": time.time() - t0, "sec_load": t_load, "sec_per_1000": (time.time() - t0) / self.P * 1000}
        self.log.append(rec)
        return rec

    def query_latent(self, t: int, top_crop: int, z_current: torch.Tensor | None) -> torch.Tensor:
        if self.query_space == "index":
            return self.Z[self.pos[int(t)], int(top_crop)].float()
        z = z_current.float()
        return F.normalize(z, dim=-1) if self.unit else z

    @torch.no_grad()
    def ranking(self, q: torch.Tensor, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Pool tiles ordered by their nearest crop's distance to q, the current tile left out. -> (tile ids, distances)."""
        d = torch.cdist(q[None, None].to(self.Z.dtype).float(), self.Z.float().flatten(0, 1)[None])[0, 0].view(self.P, N_CROPS).amin(1)
        d[self.pos[int(t)]] = float("inf")
        order = torch.argsort(d)[: self.P - 1]
        return self.pool[order.cpu().numpy()], d[order].cpu().numpy()

    def shell(self, R: float) -> tuple[int, int]:
        """0-based rank bounds [lo, hi) of the shell around rank R (1 = the nearest), holding at least n_offers tiles."""
        n = self.P - 1
        lo = max(1.0, R * (1.0 - self.shell_tol))
        hi = max(lo, R * (1.0 + self.shell_tol))
        lo, hi = int(np.floor(lo)) - 1, int(np.ceil(hi))  # ranks lo+1..hi -> 0-based [lo, hi)
        while hi - lo < self.n_offers:
            lo, hi = max(0, lo - 1), min(n, hi + 1)
            if lo == 0 and hi == n:
                break
        return lo, hi

    def offers(self, q: torch.Tensor, t: int, R: float, rng: np.random.Generator) -> tuple[list[int], dict]:
        ids, d = self.ranking(q, t)
        lo, hi = self.shell(R)
        pick = np.sort(rng.choice(np.arange(lo, hi), size=min(self.n_offers, hi - lo), replace=False))
        return [int(x) for x in ids[pick]], {"rank": pick + 1, "dist": d[pick], "shell_lo": lo + 1, "shell_hi": hi, "R": R,
                                              "d_nearest": float(d[0]), "d_median": float(np.median(d))}

    def state(self) -> dict:
        return {"Z": None if self.Z is None else self.Z.cpu(), "built_at": self.built_at, "log": self.log}

    def load_state(self, s: dict) -> None:
        self.Z = None if s["Z"] is None else s["Z"].to(self.dev)
        self.built_at, self.log = s["built_at"], s["log"]
