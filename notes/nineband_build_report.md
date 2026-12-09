# The nine-band build: the walk part, on the Mac — report (2026-12-09)

*Brief: `notes/brief_nineband_build.md` (Moe, 2026-12-08). Decisions of 2026-12-09, in chat: native crops are re-fetched at package time; storage stays uint8 and Gate 1's 1-DN test is the float round trip; the world keeps every cell (nodata included), with the base sample and the thread pool reserved by seed and taken out of the geographic world; this session builds the walks and the packages on the Mac, while the observer (D1.3) and the GAN (D2.4–D2.5) are left for the PC. Device: MacBook Pro (Apple M2 Pro, 16 GB, MPS), the tile cache on the external disk Touro (`/Volumes/Touro/MASat/s2l1c/`). Branch `sentinel-9band`.*

## Short version

- **Built and run end to end on the Mac:**
  - the nine-band store (D1.2);
  - the walker on nine bands, with the geographic and the thread compass and a fixed step budget (D2.1, D2.2);
  - the package builder (D2.3);
  - an unattended walk runner that resumes after a hard kill (D3.2, the walk half).
  - It runs on Windows unchanged: no POSIX-only calls on the walk path, atomic writes, and a device that is picked per machine (CUDA, else MPS, else CPU).
- **Gate 1, the parts that belong to the walks:**
  - the normalisation round trip passes at 5 × 10⁻¹¹ DN in float on real tiles;
  - the fetch speed is measured.
  - Dynamic World's plausibility is still open: the observer is not built.
- **Gate 2, the walk parts:**
  - a geographic walk (120 steps) and a thread walk (200 steps) run, and packages build from both conditions;
  - the kill test passes: a thread walk was hard-killed and the runner resumed it from its checkpoint without help.
- **The fetch is bound by the line, not by Hugging Face:**
  - a tile is ~10.5–13 MB (the nine band columns of one row group, read in one ranged request);
  - the Mac's line gives ~6–7 MB/s from any server, so ~1.7 s per new tile;
  - there were no 429s in ~2,900 fetches.
- **Two archive quirks were found and are handled without repairing anything:**
  - in Core-S2L1C's two-product cells (7,197 of 2,238,689), the metadata can name a product that its row does not hold (9 cases met so far, all in two-product cells);
  - whole tiles of fill (DN 0) are in the world, and the walker chooses them.
- **The fixed budget of 10,000 steps fits:** 5.5–8 h per geographic walk on the Mac's line in the regime measured (≈ 1.5 new tiles per step), up to ~36 h if the drive goes far often. Thread walks take ~35 min plus re-indexing.
- **For Moe:** the pool size, re-index cadence and rank_max (proposed: 20,000, packed, every 1,000 steps on the PC), the start lists (37 % ocean), the package weighting's start-up transient, and a radius that so far rarely leaves r_min. See "For review".

## What was built

| Piece | File | What it does |
|---|---|---|
| World index | `data/s2l1c_store.py index` | 2,245,886 metadata rows become 2,238,689 cells, one product per cell (the earliest, as the S2L2A world). Nodata is kept. Each product's processing baseline is read from its id (N0400 = 4.00): 80.8 % are ≥ 4.00. Cover classes are reused from `data/global_index.py` (land 59 %, ocean 37 %, coast 4 %). |
| Reservation | `data/s2l1c_store.py split` | A seeded permutation (seed 20261209). The base sample is taken from its front and the pool from its back, so they are nested: a larger base or pool drawn later contains the smaller one. Provisional sizes are 20,000 and 20,000. Both leave the geographic world. Start lists: `configs/nineband/start_geo.csv` (world tiles, seeded) and `start_thread.csv` (the first pool tiles, which are in every pool). |
| Store | `data/s2l1c_store.S2L1CStore` | Described in the next table. |
| Eyes | `agent/model.py`, `agent/signals.py`, `agent/eyes.py` | `in_ch` (default 3) carries the channel count. The networks, scales, crops, buffers and every other parameter are unchanged, so every earlier walk runs as before. |
| Walker | `agent/walk9.py` | The two-eye walker of generation 1, frozen (top-4, w_glance 1, temperature 0.5; drive and radius rule as G1). `nav: geo` or `thread`. A fixed step budget (`steps: 10000`, end reason `budget`). No clock and no time offer; the acquisition date is metadata. Resume from `resume.pt`, with logs flushed to `parts/`. Contact sheets in 432. |
| Thread compass | `agent/thread_compass.py` | The index holds all 16 grid-eye latents of every pool tile. The query is the chosen tile's most novel crop. The rank is R = rank_min · (rank_max / rank_min)^u, using the radius rule's u. The shell is [R(1 − 0.25), R(1 + 0.25)], widened to at least 8 tiles. 8 distinct offers are drawn uniformly from the shell (stream `shell`). The index is rebuilt every `reindex_every` steps. |
| Packages | `scripts/s2_package.py` | Curious: the top-4 cells of each step, with the centred 256 px square of each cell cut into 2 × 2 crops of 128 (or 1 × 256). Weight exp(n/τ) on crop novelty, with τ at ESS 0.5 N (G1's bisection) and mean 1, for a weighted sampler. Null: all 16 cells of each step's tile, uniform, subsampled to the curious N. Native crops are re-fetched. Output: `crops.npy` (uint8 [N, 9, px, px]), `weights.npy`, `crops.parquet`, `package.json`, and contact sheets in 432 and 843. |
| Runner | `scripts/nineband_walks.py` | Walks as subprocesses with `--resume`. It skips finished walks (`walk.json`), restarts crashed ones (they resume), honours a HALT file, and checks free disk on the runs and cache disks before each start. One log per walk. |
| Packed pool | `data/s2l1c_store.py pack` | The pool's eye views in one contiguous uint8 array in pool order. `walk9` re-indexes from it when its ids match the walk's pool, which loads ~9× faster than separate files. |
| Tests | `tests/test_nineband.py` | The constants and round trip, processing (offset, upsampling, quirks), nested reservation, the thread shell and offers, and the eyes at 9 channels. All pass. |

**The store, in order:**
- the nine band columns plus `product_id`, `grid_cell` and `cloud_mask`, read with one ranged GET per tile through the cached parquet footer (~0.94 MB per file, cached on disk);
- the offset (−1000 DN at baseline ≥ 4.00), then a clip at 0;
- the 20 m bands upsampled bilinearly to 10 m;
- Dynamic World's normalisation, with the constants copied verbatim from `single_image_runner.ipynb` at `google/dynamicworld@0dd288fae5fb5291d988e5ea3c12eb91df481ec5` (cloned to `third_party/dynamicworld`, which git ignores);
- the eyes' view: the normalised 10 m array box-averaged to 256 px per band, uint8, cached as `.npz` (591 kB);
- native 10 m on demand (`native()`);
- quirks per tile and per grid crop: fill, below-offset, saturated, and Major TOM's own cloud mask. These are never shown to the walker.

The cache is LRU-capped through `data/cache_cap.enforce`, and pinned tiles are never evicted (visited, held-out, pool).

## Measured

**Fetch (D1.2).**
- The cold bench (48 random tiles, 8 threads, a fresh cache; `notes/nineband/bench/`) gave 1.69 s per tile of wall time:
  - 10.5 MB per tile, at 6.2 MB/s in aggregate;
  - the median fetch took 12 s, because 8 run at once;
  - processing took 0.11 s per tile;
  - each tile's first touch of a parquet file also fetched its footer.
- The line, against two servers that are not Hugging Face, ran at 7.0–7.2 MB/s. The Mac is bound by its line.
- Fetching the first 400 pool tiles took 11 min 14 s (1.69 s per tile), with 0 fails, 0 retries and 0 429s.

**Compute (D2.1).**
- One walker step (9 offers, score, train, remember) takes 0.10 s on MPS and 1.09 s on CPU.
- Encoding 1,000 tiles takes 1.1 s on MPS.

**Normalisation (Gate 1; `notes/nineband/roundtrip.csv`, 8 real tiles, baselines 2.06, 5.00 and 5.09).**
- The float round trip is at most 4.6 × 10⁻¹¹ DN: **pass**.
- The uint8 step, against which the gate does not test (Moe, 2026-12-09):

| band | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B11 | B12 |
|---|---|---|---|---|---|---|---|---|---|
| median DN of the tiles | 957 | 836 | 560 | 840 | 1678 | 1886 | 1856 | 1343 | 596 |
| uint8 error, median (DN) | 2.4 | 2.5 | 3.0 | 3.4 | 5.9 | 7.0 | 6.9 | 6.6 | 3.2 |
| uint8 error, p99 (DN) | 5.1 | 5.5 | 7.7 | 9.0 | 17.4 | 22.3 | 22.6 | 19.4 | 11.5 |
| uint8 error, max (DN) | 623 | 634 | 741 | 377 | 120 | 118 | 118 | 63 | 102 |

The maxima are the brightest pixels: cloud and snow sit where the sigmoid is flat.

**Smoke walks (Gate 2).** Each condition below is one walk:

| | geo-curious (w003, 120 steps) | geo-null (w003, 80 steps, killed and resumed) | thread-curious (w000, 200 steps, pool 400, killed and resumed) |
|---|---|---|---|
| sec / step | 3.76 mean, 2.86 median | – | 0.10–0.16 |
| unique tiles | 57 | 52 | 120 |
| revisit share | 0.52 | – | 0.40 |
| remote fetches / step | 1.51 | – | 0 (pool on disk) |
| radius / rank | 15 km on 114 of 120 steps | – | R = 1 at median, max 11.3; R > 1 on 22 % |
| ground distance per step | 15 km mean | – | 8,632 km median |
| interest shares at the choice (glance / grid / progress) | 0.40 / 0.30 / 0.30 | – | – |

- The geo-null kill test: hard-killed after its step-25 checkpoint. On resume, steps 0–79 are contiguous, and so are the candidate, crop and latent logs. The Null's choice was uniform at every step.
- The thread kill test ran through the runner: `kill -9` near step 110, the runner restarted it, it resumed at step 100 and finished.

**Packages (D2.3), from the smoke walks** (`/Volumes/Touro/MASat/s2l1c/packages/smoke/`):
- curious: 1,920 crops of 128 px from 57 tiles, τ = 0.572, ESS 0.50 N, max/median 12.4, top 1 % 0.084 of the weight, top 10 % 0.315; 102 s;
- null: 1,920 crops from 52 tiles; 98 s.
- Re-fetched native crops agree with the eyes' view of the same area to within 0.84 uint8 levels in band means.

**Pilots.** One walk each, so these are hints about the machinery, not findings.

| | geo-curious w002 (600 steps) | thread-curious w000 (2,000) | thread-null w000 (2,000) |
|---|---|---|---|
| wall time | 1.08 h (the line was shared with the pool download for ~55 min) | 10.8 min | 11.2 min |
| sec / step | mean 6.45, median 0.20, p90 21.2 | 0.21 | 0.22 |
| remote fetches / step | 1.53 (9.1 MB each; 8.4 GB in all) | 0 | 0 |
| unique tiles | 289 | 845 of the 2,000-tile pool | 1,120 of 2,000 |
| revisit share | 0.52 | 0.58 | 0.44 |
| radius / rank | 15 km on 86 % of steps; p99 82 km, max 159 km | R = 1 on 54 %, at R_max (200) on 17 % | R = 1 on 64 %, at R_max on 17 % |
| ground distance per step | 15 km mostly | median 7,948 km | median 7,764 km |
| cover | ocean 95 %, coast 5 % (it stayed around the Chagos Archipelago) | land 73 %, ocean 17 %, coast 10 % | land 69 %, ocean 26 %, coast 4 % |
| interest shares (glance / grid / progress) | 0.17 / 0.56 / 0.26 | 0.38 / 0.37 / 0.25 | 0.35 / 0.37 / 0.28 |
| index builds (s, 2,000 tiles) | – | 14.5, 39.6, 27.6, 16.8 | 13.5, 29.7, 28.9, 24.8 |

Every geographic walk so far fetched 1.1–1.5 new tiles per step: 1.08 for geo-null w003 (80 steps), 1.51 and 1.53 for the two geo-curious walks. They spent 86–95 % of steps at r_min, because neighbouring offers overlap and half the steps return.

**Projection for a 10,000-step geographic walk (D1.2).**
- **On the Mac's line** (~7 MB/s, ~1.3–1.9 s per new tile):
  - in the regime measured (≈ 1.5 new tiles per step): 2.0–2.9 s per step, so **5.5–8 h per walk**, ~150 GB downloaded;
  - if the drive spends much more time far out (all 8 offers new, new footers): up to ~13 s per step, **~36 h**.
- **The line is shared,** so four geographic walks cost the sum of their downloads whether they run in parallel or not: **22–32 h** in the measured regime, up to ~6 days in the worst case.
- **Limits:** no 429 in ~3,600 fetches today (~40 GB). The cache grows by ~0.6 MB per unique offered tile, ~10 GB per walk.
- **Verdict:** 10,000 steps fit the window, so the budget stays at 10,000 (brief 1.5). The PC's own line was not measured; it sets the real figure if the walks run there.

**Pool size and re-index cadence (D2.2): a proposal; Moe decides.**
- **Measured, on the Mac with the pool on Touro (USB):**
  - one thread step takes 0.10–0.22 s;
  - re-indexing costs about 1 s per 1,000 tiles to encode (MPS);
  - loading 1,000 tiles costs 33.7 s from separate cache files, 3.7 s from a packed pool (`data/s2l1c_store.py pack`: one contiguous uint8 array, read sequentially at ~160 MB/s, possibly helped by the page cache), and 7–20 s from the pack with two walks reading at once.
  - A 10,000-step thread walk is therefore ~35 min of stepping. At the brief's 10 %, re-indexing may take ~3.5 min of it.
- **Why the pool must be large:** the thread-curious pilot visited 845 of 2,000 pool tiles in 2,000 steps. A 10,000-step walk would visit several thousand distinct tiles, so a pool much smaller than ~20,000 would be largely used up, and the rank shells would wrap round the same few thousand tiles.

| pool P | download (Mac line) | eye cache + pack on disk | one re-index from the pack (Mac / Touro) | re-indexes in 10 % of a walk | cadence |
|---|---|---|---|---|---|
| 10,000 | ~105 GB, ~4.5 h | 5.9 + 5.9 GB | ~45–90 s | 2–4 | every 2,500–5,000 steps |
| **20,000 (proposed)** | ~210 GB, ~9 h | 11.8 + 11.8 GB | ~90–180 s | 1–2 | every 5,000 steps on the Mac; on the PC (NVMe, the pack in RAM) likely every 1,000 |
| 50,000 | ~525 GB, ~22 h | 30 + 30 GB | ~4–8 min | < 1 | the 10 % bound cannot be met on the Mac |

- **Proposal: P = 20,000** (the provisional reservation), packed, with reindex_every 1,000 if the thread walks run on the PC, or 5,000 if they run on the Mac. Re-measure on the PC before fixing it. **Not fixed until Moe answers.**
- **rank_max:** at the provisional 0.1 P, both thread pilots sat at the cap on 17 % of steps, about as often as G1's walkers made 90° boredom jumps. Whether to keep 0.1 P for P = 20,000 (rank 2,000) is part of the same decision. It is a premise to name.

## Deviations from the brief, and choices made here

1. **The cache is on Touro,** not on the PC's disk; the path is a setting (`cache_dir` or `$EO_S2L1C_CACHE`).
2. **Native crops are not stored at walk time** (Moe, 2026-12-09). The archive is static, so re-fetching gives the same array, as checked above. Packages therefore cost a second download of the visited tiles only.
3. **The 1-DN gate is the float round trip** (Moe, 2026-12-09). The uint8 step is in the table above.
4. **Fill and below-offset values are clipped to 0 before the log** (set by hand). Fill pixels become uint8 codes 1–4, as stored. Both shares are logged as quirks.
5. **Two-product cells.**
   - The index takes the earliest product per cell. Where that product's row holds the cell's other product (met 9 times, all in two-product cells), the store takes the product as stored and uses that product's baseline for the offset. The discrepancy is recorded in `cache/meta/rowfix/<idx>.json`.
   - A row from a different cell stops the fetch with an error.
6. **The thread query is read from the index** (`query_space: index`): the latent of the chosen tile's most novel crop as the index encoded it, so query and index come from the same network. The other reading of the brief (the eye's current latent against a stale index) is `query_space: current`.
7. **The thread walk's first query is a seeded random crop of the start tile.** With an empty memory every crop's novelty is 0.
8. **No forgetting set.** G1's (`forget_mission.csv`) was Landsat tiles, and no nine-band set has been chosen.
9. **The held-out set:** the same 200 tiles of the geographic world for every walk (seed 12345), pinned in the cache.
10. **Geographic offers on a world with holes.** The base and pool tiles are not offered by the geographic compass. The compass snaps to the nearest remaining cell, as it did over the Landsat world.

### Set by hand, and left to emerge (the walk part)

| Set by hand (premises) | Left to emerge |
|---|---|
| the world: Core-S2L1C, one product per cell (the earliest), nodata kept, nine bands, the offset rule, the clip at 0, bilinear 20 m → 10 m, DW's normalisation, uint8, box 1068 → 256 | what the eyes find novel in it |
| the base and pool reservation (seed 20261209, provisional 20,000 / 20,000) and the uniform start lists (ocean included) | where each walk goes |
| the walker of G1 with in_ch 9 (scales, top-4, w_glance 1, temperature 0.5, drive, radius rule r_min 15 km, r_max 2,000 km, δ 0.25) | the drive, the radius sequence, revisits |
| the thread compass: the query crop and space, shell_tol 0.25, rank_min 1, rank_max (provisional 0.1 × pool), n_offers 8, reindex_every (provisional) | the rank sequence, the geographic spread of thread steps |
| the step budget (10,000) | – |
| packages: the centred 256 px square per cell, 2 × 2 crops at 128 px, exp(n/τ) at ESS 0.5 N on raw crop novelty, the Null subsample | the weight concentration |

## For review (Moe)

1. **Pool size, re-index cadence and rank_max (D2.2; always yours).** The proposal is P = 20,000, packed, re-indexing every 1,000 steps on the PC or 5,000 on the Mac, rank_max 0.1 P (see the table above).
2. **Start lists.** They are uniform over the archive, so 37 % of starts are open ocean. Geo seeds 0 and 1 both start at sea (`start_geo.csv`, rows 0–1); w002 starts by the Chagos Islands. Keep them as stored, or draw starts from land and coast only? Either way it is a premise to name.
3. **The weighting's start-up transient.** Raw crop novelty is highest while the memory is nearly empty. In the 120-step smoke package, the steps before step 12 hold 27 % of the weight, and the 40 heaviest crops all come from steps 4–13. In a 10,000-step walk this is a small share of steps but the heaviest crops. The options: keep it (as G1, which weighted the z-scored interest instead); leave the drive's warm-up steps (the first 50) out of the package; or weight on crop novelty z-scored by the walker's own running norm. The weighting is yours to change.
4. **Whole fill tiles.** They are in the world, and the curious walker chose them three times in 120 steps on an Arctic coast. Kept as stored (they are measured and never shown), unless you decide otherwise.
5. **The base and pool sizes** stay provisional until your answer to 1; the reservation is nested, so it can grow without redrawing.
6. **The radius rarely leaves r_min on the geographic compass** (86–95 % of steps in two curious walks: an Arctic coast and the Chagos Archipelago, where the w002 pilot never left the ocean in 600 steps). The drive and the radius rule are G1's, unchanged, and both are premises. A full 10,000-step walk will show whether the walker gets bored, so this is only a note, not a reason to change anything now.

## Not done here (left for the PC, per the session's scope)

- The observer, D1.3: Dynamic World in TensorFlow and OmniCloudMask, with the thresholds fixed on real data. Gate 1's "DW looks plausible" waits for it.
- The GAN, D2.4–D2.5: the loader, smoke training, s/kimg and the resolution rule.
- D3.1, the whole chain small; D3.3, the queue.
- The PC's own fetch measurement. Copy `cache/meta/` from Touro to the PC's cache and it skips every footer fetched here.
