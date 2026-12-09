Rewritten by Claude Code at the end of every cycle. Last update: 2026-12-09, 13:30 (the Charter for the nine-band world and the Landsat 1 work removed from this branch; the nine-band build, the walk part, on the Mac: store, walker with both compasses, packages and the walk runner built and run end to end; `notes/nineband_build_report.md`. The observer and the GAN wait for the PC. Nothing long is started until Moe says go).

# Where we are, in thesis terms
The thesis has moved to an operational contrast (`notes/brief_nineband_build.md`, Moe, 2026-12-08). The same nine bands are seen by an untasked eye, the walker, and by a tasked eye, Dynamic World. The two eyes share their senses and differ in their purpose.

- **The Landsat 1 work** (generations 1–4 reported, G5 stopped early, the upscaler) stays on the `landsat-1` branch and is not extended.
- **Nothing in the nine-band world is evidence yet.** Only smoke walks have run: one walk per condition, 80–200 steps. The numbers below describe the build, not the walkers.

## RQ1:
How do practices of moving without a predetermined destination, like wayfaring or the dérive, translate to an untasked, step-wise traversal of the planetary image, already cut into scenes, scan lines and tiles?

- **The world** is Major TOM Core-S2L1C: 2,238,689 cells, one product per cell (the earliest), with nodata kept.
  - Cover: land 59 %, ocean 37 %, coast 4 %.
  - 80.8 % of the products are at processing baseline ≥ 04.00, which gets the 1000 DN offset.
- **The world has holes by design:** the base-GAN sample and the thread pool are reserved by seed (20261209; provisional 20,000 each) and are not offered by the geographic compass, which snaps to the nearest remaining cell.
- **No clock, no time offer:** Core holds one acquisition per cell, so the walk is a movement in space only. The acquisition date is metadata.
- **The archive shows itself in two quirks, kept as stored:**
  - in 7,197 two-product cells, the metadata can name a product that its row does not hold (9 cases met so far, all in two-product cells);
  - whole fill tiles (DN 0) are in the world, and the curious smoke walk chose them three times in 120 steps on an Arctic coast.
- **The two compasses move differently, as built** (smoke, not evidence): the geographic walk stepped 15 km on 114 of 120 steps; the thread walk's steps had a median ground distance of 8,632 km.

## RQ2:
Which paths do algorithms driven by novelty, learning progress and boredom cut through the computational planetary image, and how much of their attention follows the terrain, how much the idiosyncrasies of their perception?

- No walks beyond smoke. The walker is generation 1's two-eye walker, frozen, with nine input channels (top-4, w_glance 1, temperature 0.5, the G1 drive and radius rule).
- The logs every readout needs are in place: per step, the tile, the novelty of every grid cell, the top-4 cells, the interest split, and the drive and radius (or rank).

## RQ3:
What do GANs trained recursively on these paths construct, and do their worlds drift across generations towards the planet or towards the apparatus, depending on whether paths are curated by whole places or by fragments, compared with a recursive loop without intrinsic motivation?

- No GAN and no observer yet. Both are next, on the PC (D1.3, D2.4–D2.5).
- **Packages build from both conditions** (from the smoke walks): curious attended crops weighted at ESS 0.5 N, Null crops uniform at the same N. Curious 1,920 crops of 128 px from 57 tiles (τ = 0.572, ESS 0.50 N, max/median 12.4); null 1,920 crops from 52 tiles.

# Decisions taken since the last update, and why
- **Moe, 2026-12-08, the nine-band brief:**
  - the world: Core-S2L1C, nine bands (Dynamic World's inputs), in Dynamic World's normalised array for walker, GAN and observer;
  - no time offer; two compasses, geographic and thread (rank shells set by the radius rule);
  - a fixed step budget of 10,000;
  - geo-curious, geo-null, thread-curious, thread-null, two seeds each;
  - a base GAN plus one fine-tune per walk (curious on attended crops, weighted; null on all crops, uniform; equal sizes and kimg);
  - 256 or 128 px by measured speed; a two-week unattended queue starting in about two weeks.
  - Why: the operational contrast. Any difference between the two eyes comes from the drive, not the sensorium.
- **Moe, 2026-12-09, for the build:**
  - native crops are re-fetched at package time, not stored at walk time;
  - storage stays uint8, and Gate 1's 1-DN test is the float round trip (the uint8 step is reported);
  - the world keeps every cell, nodata included; base and pool are reserved by seed and taken out of the geographic world;
  - the walks and packages are built on the Mac; the observer and the GAN on the PC;
  - the external disk Touro holds the tile cache.
- **Moe, 2026-12-09, the Charter:**
  - the research questions keep their wording (RQ2 shortened by Moe); only the evidence lists changed;
  - "The recursion" keeps its paragraph as the long-term idea, with a new section for generation one in the nine-band world;
  - the milestones are the brief's sequence only;
  - the quirks rule carries over, adapted: nothing repaired apart from the offset and the normalisation.
- **Moe, 2026-12-09, the Landsat 1 work removed from this branch:**
  - 299 tracked files went: experiments 10–12, generations 1–5, the recursion and upscaler reports, the Landsat briefs, configs, analysis, data modules and scripts, and the presentation figures. All of it is on `landsat-1`.
  - Kept, because the nine-band build or the brief uses it: the agent code (including `agent/clock.py` and `agent/walk.py`), `data/tile_store.py`, `global_index.py`, `cache_cap.py`, the supervisor (`scripts/g1_pipeline.py`, `g1_lib.py`, `g1_job.py`, `g1_task.ps1`, `g1_verify.py`), `gen/g1_gan.py`, the StyleGAN patches, `analysis/e12/contact_sheet.py` (imported by `walk.py`) and `configs/gen1/curious.yaml` (cited by the nine-band configs).
  - Experiments 01–09 stay. `CHANGELOG.md` and `notes/06_characters/expectations.md` stay whole, as history.
  - The git-ignored Landsat data on the Mac (`data/landsat1/` 16 GB, `data/landsat/` 2.5 GB, and the Landsat runs in `runs/`) is on no branch and was left on disk.
  - The nine-band code was checked after the removal: it imports and its 5 tests pass.
- **Within the build** (`notes/nineband_build_report.md`, "Deviations"):
  - a separate walk module (`agent/walk9.py`), so the Landsat walker is untouched;
  - the cache is on Touro, bounded (LRU, 150 GB cap per walk config);
  - one ranged request per tile, with the parquet footers cached and portable;
  - the reservation is nested, so a larger pool or base needs no redraw;
  - where the metadata names a product its row does not hold, the stored product is taken, with its own baseline for the offset, and the discrepancy recorded;
  - fill and below-offset values are clipped to 0 before the log;
  - the thread query is read from the index (`query_space: index`);
  - the thread walk's first query is a seeded random crop;
  - a packed pool for re-indexing (33.7 → 3.7 s per 1,000 tiles to load);
  - no forgetting set;
  - the held-out set is 200 world tiles (seed 12345);
  - a walk runner that resumes, honours a HALT file and checks disk (the kill test passed).

# Waiting for Moe
- **The pool size, re-index cadence and rank_max** of the thread compass (D2.2; always yours). Measured: 1,000 tiles encode in 1.1 s on MPS; the thread-curious pilot visited 845 of 2,000 pool tiles in 2,000 steps. Proposed: P = 20,000, packed, re-indexing every 1,000 steps on the PC (5,000 on the Mac), rank_max 0.1 P (the pilots sat at the cap on 17 % of steps).
- **The start lists:** uniform over the archive, so 37 % of starts are open ocean (both geo seeds start at sea). Keep, or land and coast only? Either way a premise.
- **The weighting's start-up transient:** in the smoke package, the first 10 % of steps hold 27 % of the weight. Keep it, leave the drive's first 50 steps out, or weight on z-scored novelty.
- **Whole fill tiles:** kept as stored unless you decide otherwise (the curious smoke walk chose them three times in 120 steps).
- **The base and pool sizes:** provisional until the pool answer; the reservation is nested, so it can grow without redrawing.
- **The radius rarely leaves r_min** on the geographic compass (86–95 % of steps in two curious walks). Only a note until a full walk; nothing changed.
- **Where the geographic walks run:** the Mac's line gives 5.5–8 h per walk in the measured regime; the PC's line is not measured.
- **From the Charter edit:**
  - RQ2 no longer names the artefacts of the instrument. Does "quirk selection" stay in its evidence?
  - RQ1 ("scan lines") and RQ3 ("across generations") keep Landsat-era wording.

# Backlog, in order
1. **On the PC:**
   - D1.1: free disk, GPU model and clock; confirm the scheduled task `eo_hike_g1` cannot restart anything;
   - D1.3: the observer (Dynamic World in TensorFlow, OmniCloudMask, the readout function, illegibility thresholds fixed on real data and dated in `expectations.md`); Gate 1 then needs "DW is plausible on known places";
   - D2.4–D2.5: the 9-channel GAN code, `--augpipe=bg`, smoke training at 128 and 256 px, s/kimg, the resolution rule and kimg budgets proposed;
   - the PC's own fetch measurement, after copying `cache/meta/` from Touro.
2. **The thread shell edges:** set from the pilots once the pool size is decided (set by hand, named as a premise).
3. **D3:** the whole chain small (500-step walks, 50 kimg fine-tunes, the observer on 500 samples each); the supervisor's training half (GAN jobs, snapshot pruning, GPU clock logging) and its kill test; the queue proposed with its projected finish.
4. **Before the queue:** predictions drafted for sign-off, the build report complete, `STATE.md` and `CHANGELOG.md`. Then wait for "go".

# Next milestone and its risk
- **Go/no-go, then the queue** from around 22 December 2026, about two weeks unattended (base GAN, thread walks, 8 fine-tunes, readouts). Hand-in is planned for 11 February 2027.
- **Risks:**
  - **The old Landsat pipeline on the PC:** the scheduled task `eo_hike_g1` was still enabled at the last update, held only by `halt` in `runs/g1/pipeline_state.json`. On this branch its later stages call scripts that are now removed. Disable the task, or keep `halt`, before checking this branch out on the PC.
  - **The geographic walks are bound by the network:** on the Mac, 2.0–2.9 s per step at ≈ 1.5 new tiles per step, so 5.5–8 h and ~150 GB per 10,000-step walk; up to ~36 h if the drive goes far often. No 429 from Hugging Face in ~3,600 fetches. The PC's line is not measured.
  - **Dynamic World is not yet checked on real tiles.** If it misreads them, stop and fix the normalisation before anything else.
  - **The GPU clock changed during G5** (cause unknown). Check it before any training.
  - **Disk:** the queue's need is not yet projected against the PC's free space (stop and ask below a 20 % margin). The Mac's internal disk has ~27 GB free (Time Machine local snapshots); about 25 GB of it is git-ignored Landsat data and runs.
  - **Two seeds per condition:** every comparison is a hint.
  - **Nothing is committed yet:** the nine-band build and the removal of the Landsat files are in the working tree only.
