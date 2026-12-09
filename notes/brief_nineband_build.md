# Brief: the nine-band build

Sentinel-2 L1C in nine bands, Dynamic World as the operational observer, a base GAN with fine-tunes, two compasses. A 2–3 day build that runs end to end, ending in a go/no-go test. Nothing long is started until Moe says go.

Written 2026-12-08 from Moe's decisions in chat. Read `CHARTER.md`, `STATE.md` and this brief before starting.

## 0. What changes, and why

The Landsat 1 work stays on `landsat-1` and is not extended. The thesis moves to an operational contrast: the same nine bands seen by an untasked eye (the walker) and by a tasked eye (Dynamic World, a near-real-time land-cover model). The two eyes share their senses and differ in their purpose. Any difference they show comes from the drive, not the sensorium.

- Work on a new branch, `sentinel-9band`, cut from `landsat-1`. That keeps the agent code, the supervisor pattern (`scripts/g1_pipeline.py`, `g1_job.py`, `g1_task.ps1`) and the StyleGAN environment and patches (`scripts/stylegan2ada_g1.patch`, `stylegan3_torch2.patch`, `.venv-sg`).
- The Sentinel-2 RGB tile store on `curious_and_bored` (`data/tile_store.py`, Core-S2L2A thumbnails) is the starting point for the new store.

## 1. Decisions taken (Moe, 2026-12-08)

1. **World:** Major TOM Core-S2L1C, nine bands: B2, B3, B4, B5, B6, B7, B8, B11, B12. These are Dynamic World's inputs.
2. **No time offer.** Core holds one acquisition per cell, so the compass is latitude and longitude only. The acquisition date is logged as metadata.
3. **The walker's eyes see all nine bands,** in the same Dynamic World-normalised array as the GAN and the observer. Human-facing renderings are composites chosen per figure: RGB 4-3-2, CIR 8-4-3, SWIR 12-8-4. Each figure names its composite.
4. **Two compasses:**
   - **Geographic:** the existing compass and radius rule, minus the time offer. Tiles are fetched globally on demand.
   - **Thread:** offers are the tiles whose crops lie nearest, in the walker's own grid-eye latent space, to the crop that drew its attention. It runs on a fixed pool of pre-downloaded tiles. The drive sets the step as **rank shells**: when interested, the nearest neighbours; when bored, tiles from a further latent shell. This is the radius rule expressed in neighbour ranks.
5. **Ending:** a fixed step budget, the same for every walk. The budget is 10,000 steps unless the fetch speed measured on day 1 makes that impossible; if so, report it and ask before changing the number.
6. **Conditions and seeds:** geo-curious, geo-null, thread-curious, thread-null, two seeds each, for 8 walks in total. Two seeds give a hint, not a lead (see the Charter).
7. **GAN:** StyleGAN2 config with 9-channel input. Train one base model on a random Major TOM sample, then fine-tune one model per walk on top of it.
   - Curious fine-tunes train on the **attended crops**: native 10 m crops inside the grid cells that drove each choice, weighted by crop novelty.
   - Null fine-tunes train on all native crops of their tiles, uniformly.
   - Package sizes are equal across conditions, and the kimg budget is identical for every fine-tune.
8. **GAN size by measured speed:** 256 px if the full queue fits the time window at the measured s/kimg, otherwise 128 px (see D2.5).
9. **Pool size and re-index cadence for the thread compass:** measured first, then proposed to Moe (see D2.2).
10. **Time window:** the queue must run unattended for about two weeks, starting in about two weeks from now. The build gets 2–3 days plus one repair cycle.
11. **Disk:** 500 GB – 1 TB free on the PC. Check the actual figure first.

## 2. Set by hand in this build (every finding names them)

- The world and its cuts: Major TOM Core, L1C, one acquisition per cell, nine bands, Dynamic World's normalisation.
- The eyes' scales: the glance sees the whole tile at about 333 m per pixel; the grid is 4 × 4 crops of 64 px at about 83 m per pixel, inherited from the two-eye walker.
- The radius rule, and its rank-shell form in the thread compass.
- The fixed step budget.
- The crop weighting: exp(I/τ) at ESS 0.5 N, inherited from G1.
- The base sample, the fine-tune kimg, and ADA geometric-only augmentation.
- The observer itself: Dynamic World as archived, with the illegibility thresholds fixed on real data.

## 3. Out of scope for this build

The recursion beyond one generation, latent walks in the new GANs, operational metamers, the conditional GAN, an RGB-eyed control walker and rendering choices offered to the walker. All of these are possible later. None of them goes into the queue.

## 4. The build, day by day

### Day 1: world and observer

**D1.1 Branch and machine**
- Create the `sentinel-9band` branch.
- Record the free disk space, the GPU model and the GPU clock. The clock changed during G5 (see `STATE.md`, risks). Check it before any training.
- Confirm that the scheduled task `eo_hike_g1` cannot restart anything.

**D1.2 The nine-band tile store (`data/s2l1c_store.py`)**
- Read the nine band columns of Major TOM Core-S2L1C, fetching only the columns needed, as the RGB store does for `thumbnail`. Bilinearly upsample the 20 m bands to 10 m, as Dynamic World does. Stack in Dynamic World's band order.
- **Radiometric offset:** for processing baseline ≥ 04.00, subtract 1000 DN before scaling. Read the baseline from each product's metadata.
- **Normalisation:** use Dynamic World's log-and-sigmoid with its per-band constants. Copy the constants verbatim from `single_image_runner.ipynb` in the archived `google/dynamicworld` repository and record the commit hash. If they can't be found or don't reproduce, stop and ask. Do not re-derive them.
- **Storage:** uint8 (× 255) in the normalised space. Provide two outputs:
  - a low-resolution view for the eyes;
  - native 10 m crops for the GAN.
- **Measure and report:**
  - bytes and seconds per tile;
  - how often HF 429s occur, and how long they last;
  - seconds per walk step, including 8 offers;
  - a projection for a 10,000-step walk.

**D1.3 The observer (`observe/` module)**
- Clone `google/dynamicworld` and pin the TensorFlow version. Load the forward SavedModel and run it on about 200 real tiles.
  - Check whether it returns logits or probabilities.
  - Check the outputs on known places: rivers should come out as water, cities as built.
  - If it's quick, check agreement on the Zenodo expert test tiles.
- **One readout function** for any set of 9 × H × W arrays. It returns:
  - the class profile (mean probability per class, and an argmax histogram);
  - the illegible share;
  - the entropy map;
  - the cloud share from OmniCloudMask (Red, Green, NIR: B4, B3, B8);
  - the spectral-impossibility share: the minimum Mahalanobis distance to a per-class Gaussian mixture fitted on real pixels, flagged above the χ²₉ 99.9 % quantile, and checked against the nearest real spectrum.
- **Fix the thresholds on real data, before any GAN data:**
  - illegible = max-probability below the 5th percentile of real clear tiles, or normalised entropy above the 95th percentile;
  - record both in `expectations.md` with the date.
- Apply the same centre-crop protocol to real and generated images, because the edges of 128 px chips lack context.

**Gate 1:**
- Dynamic World looks plausible on known places.
- The normalisation round-trip is accurate to within 1 DN.
- The readout runs on 200 tiles in minutes.
- The fetch speed is measured.

### Day 2: walker, thread compass, GAN

**D2.1 The walker on nine bands**
- `TwoEye` takes 9 input channels. The scales are unchanged from the two-eye walker. Inputs are the normalised uint8 arrays.
- Remove the time offer from the geographic compass (`agent/compass.py` and `walk.py`).
- Implement the fixed step budget.
- Log per step:
  - the tile;
  - the novelty of every grid cell;
  - the top-k cells (k = 4);
  - the interest split into glance, grid and progress;
  - the drive and the radius.

**D2.2 The thread compass (`agent/thread_compass.py`)**
- **The pool:** pre-downloaded tiles stored at the eyes' resolution plus native crops, disjoint from the base-GAN sample.
- **The index:** the grid-eye latents of all 16 crops of every pool tile.
- **The query:** the latent of the crop with the highest novelty at the current step.
- **The offers:** 8 distinct tiles, not the current one. They are drawn from a neighbour-rank shell that the drive sets with the radius rule: log-linear in rank, as distance is in kilometres. r_min maps to the nearest ranks and r_max to a far shell. Calibrate the shell edges on a pilot walk, and report them as set by hand.
- **The Null:** a uniform choice among the same offers, as the geographic Null does. As on Landsat, the Null's shell follows its own drive; name this in every finding.
- **Re-indexing:** the eye learns, so the index goes stale. Measure the seconds to index 1,000 tiles, then propose to Moe a pool size (within the disk budget) and a cadence at which re-indexing costs at most about 10 % of walk time. Wait for his answer before fixing either.
- Log the geographic position of every step as a readout only. It never steers.

**D2.3 Packages**
- **Curious:**
  - for each step's top-k grid cells, cut native crops inside the cell; a cell covers about 267 native pixels, which gives 4 crops at 128 px or 1 at 256 px;
  - weight = exp(I/τ) on crop novelty, at ESS 0.5 N (the G1 rule).
- **Null:** all native crops of the visited tiles, uniform, subsampled to the curious package's N.
- Each package ships with a contact sheet in 4-3-2 and 8-4-3.

**D2.4 GAN code**
- Start from the working StyleGAN env and patches. Change only what follows:
  - a `.npy` dataset loader for 9 × H × W arrays;
  - `--augpipe=bg` (no colour operations: the colour path crashes on 9 channels);
  - `--metrics=none`;
  - snapshot grids rendered in both 4-3-2 and 8-4-3;
  - mirror on.
- Implement the weighting as integer repeats or a weighted sampler, whichever the existing G1 code already uses.

**D2.5 Smoke training and the resolution rule**
- The base sample is a random set of Major TOM tiles, disjoint from the pools and from every walk.
- Run 2–4 h at 128 px and a short run at 256 px, and record the s/kimg for each.
- **The rule:** 256 px if the base model plus 8 fine-tunes (identical kimg each), plus walks and readouts, fit in about 10 days at the 256 rate, leaving a 4-day buffer. Otherwise 128 px.
- Propose the kimg budgets and the decision to Moe.

**Gate 2:**
- A walk of a few hundred steps runs with each compass.
- A package builds.
- The smoke run shows structure in both composites by about 200 kimg.
- s/kimg is measured at both sizes.

### Day 3: end to end, robustness, go/no-go

**D3.1 The whole chain, small**
- Run 500-step walks: one geo-curious, one geo-null, one thread-curious and one thread-null.
- Build packages from them and fine-tune each for 50 kimg from the smoke base.
- Generate 500 samples per GAN and run the observer.
- Produce one report table: class profile, illegible share, cloud share and impossibility share for each training package and each GAN, against the base. The readouts must take under an hour.

**D3.2 The supervisor**
- Reuse the G1 pattern:
  - a queue file and `DONE` markers;
  - auto-resume from the latest snapshot;
  - a halt file;
  - pruning to the last three snapshots plus every tenth;
  - logging of GPU clock and temperature;
  - a disk check before each job.
- During every fine-tune, run the observer on 200 samples at each kept snapshot. The class profile over kimg is the convergence check.
- **Kill test:** hard-kill a training job and a walk, then confirm both resume without intervention.

**D3.3 The queue, proposed but not started**
- **Order:**
  1. the base GAN, with the geo walks running alongside it if the measured GPU load allows;
  2. the thread walks;
  3. 8 fine-tunes;
  4. observer readouts.
- Show the projected finish time against the window.

**Go/no-go:**
- every gate has passed;
- the kill test resumes;
- the chain runs end to end;
- the queue fits the window with a 4-day buffer.

If the 256 px rate doesn't fit, use 128. If Dynamic World misreads real tiles, stop and fix the normalisation before anything else.

## 5. Before the queue starts

- Draft dated predictions in `expectations.md` for Moe to sign off. Do not add predictions of your own after he has seen any GAN data.
- Write a build report (`notes/nineband_build_report.md`): every measured number, every deviation from this brief, and everything set by hand.
- Rewrite `STATE.md` and add a `CHANGELOG.md` entry.
- **Then wait for Moe's "go".**

## 6. Stop and ask (do not decide alone)

- The normalisation constants can't be verified, or Dynamic World looks wrong on real tiles.
- The fetch speed makes 10,000-step geographic walks infeasible within the window.
- The pool size and re-index cadence (always ask).
- The resolution and kimg budgets (always propose, never fix).
- Any change to the eyes, the radius rule, the ending or the weighting.
- Disk space below what the queue needs, with a 20 % margin.

## 7. Readouts after the run (planned now, built only if time allows before the queue)

For each walk and each GAN, against its training package and against the base:

- the class profile;
- the illegible share and the legibility gap;
- the cloud share;
- the impossibility share, cross-tabulated against illegibility (the four quadrants);
- the distance from the base: the change in class profile, and spectral statistics such as per-band Wasserstein distance and the 9 × 9 correlation matrix;
- for the thread compass, the geographic spread of its steps against the geographic walks.

Each comparison is curious against Null, with two seeds, so the results are hints.
