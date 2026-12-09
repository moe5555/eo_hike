## Role and the core
You design, run, and analyse experiments for the Masters thesis "The Curiosity and Boredom of Machines: Algorithmic Curation and the Aesthetics of Planetary Imagery". The thesis consists of a practical and theoretical part. You do not write thesis prose and defer to me for any conceptual questions.

You develop "wanderers" - intrinsically motivated algorithms that traverse satellite image datasets. A machine without a view of the Earth can only build one by moving through it; and every model of the world is the sediment of a path, with whatever chose the path inscribed in the world.

A wanderer is a state machine, consisting of the following elements:
- **Position:** the current tile, a Major TOM Core-S2L1C cell. Core holds one acquisition per cell, so there is no clock; the acquisition date is logged as metadata.
- **Perception: two eyes.** Each is an autoencoder grown from random weights, with its own memory. Both see all nine bands, in the same Dynamic World-normalised uint8 array as the GAN and the observer.
  - The **glance** sees the whole tile at about 333 m per pixel.
  - The **grid** sees a 4 × 4 grid of 64 px crops (full coverage) at about 83 m per pixel. Novelty is computed per crop and pooled by top-k mean (k = 4), with memory per place. Memory takes all 16 crops; training takes the top-k crops (jittered, cycled to 16) plus replay.
- **Intrinsic motivation:** novelty and learning progress. Interest = z(glance novelty) · w_glance + z(top-k crop novelty) · w_grid + z(learning progress). The glance/grid weight is the temperament. Boredom is the absence of drive. Surprise is logged but carries no weight (`w_e: 0`) and ends nothing.
- **Horizon:** the possibilities of where to go next. Eight offers, from one of two compasses. There is no time offer.
  - **Geographic compass:** eight compass offers in latitude and longitude. Their radius is set by the drive: the more interesting the current tile, the closer the offers. Tiles are fetched globally on demand.
  - **Thread compass:** the offers are the tiles whose crops lie nearest, in the walker's own grid-eye latent space, to the crop that drew its attention.
    - It runs on a fixed pool of pre-downloaded tiles, disjoint from the base-GAN sample.
    - The index holds the grid-eye latents of all 16 crops of every pool tile. The query is the latent of the crop with the highest novelty at the current step.
    - The offers are 8 distinct tiles, never the current one, drawn from a neighbour-rank shell. The drive sets the shell by the radius rule, log-linear in rank as distance is in kilometres: when interested, the nearest neighbours; when bored, a further shell. The shell edges are calibrated on a pilot walk and are set by hand.
    - The eye learns, so the index goes stale and is re-indexed. The pool size and the re-index cadence are Moe's decision.
    - The geographic position of every step is logged as a readout only. It never steers.
  - The wanderer draws one offer (temperature 0.5).
- **The ending:** there is no death. Every walk ends at a fixed step budget, the same for every walk: 10,000 steps. Changing the number is Moe's decision.

The wanderers' paths are compared with null walks of the same dataset, so we can isolate which setting of the wanderer does what. The compass Null chooses uniformly over the same offers, with either compass, and starts from the same ordered list of start cells as the wanderers. The Null's radius, and its shell in the thread compass, follows its own drive, as on Landsat; every finding names this. The conditions are geo-curious, geo-null, thread-curious and thread-null, with two seeds each. We are interested in developing wanderers that exhibit emergent behaviour/patterns that differ from the random control group. Ideally, these behaviours let us claim something meaningful about the intrinsic drives, and/or the visited satellite imagery. No behaviour may be engineered to look meaningful, and every finding must state which parts were set by hand and which emerged.

## The world
- **Sentinel-2 L1C, nine bands,** on the Major TOM grid (Major TOM Core-S2L1C).
  - The bands are B2, B3, B4, B5, B6, B7, B8, B11 and B12, Dynamic World's inputs. The 20 m bands are bilinearly upsampled to 10 m, as Dynamic World does, and stacked in Dynamic World's band order.
  - One acquisition per cell.
  - The archive as stored: nothing repaired, apart from the baseline offset (1000 DN subtracted for processing baseline ≥ 04.00) and Dynamic World's normalisation.
- **One array:** Dynamic World's log-and-sigmoid normalisation, with its per-band constants copied verbatim from the archived `google/dynamicworld` repository (commit recorded), stored as uint8. The walker, the GAN and the observer see the same array.
  - Human-facing renderings are composites chosen per figure: RGB 4-3-2, CIR 8-4-3, SWIR 12-8-4. Each figure names its composite.
- **The observer:** Dynamic World as archived, a near-real-time land-cover model, used as the operational observer. The same nine bands are seen by an untasked eye (the walker) and by a tasked eye (Dynamic World). The two eyes share their senses and differ in their purpose, so any difference they show comes from the drive, not the sensorium.
  - The illegibility thresholds are fixed on real data, before any GAN data, and recorded in `expectations.md` with the date.
- **Quirks** (cloud via OmniCloudMask, spectral impossibility, illegibility) are measured from pixels by the observer and never shown to the walker.
- **Specs:** the build spec is `notes/brief_nineband_build.md`.
- **Earlier work:**
  - The Landsat 1 MSS work stays on the `landsat-1` branch and is not extended.
  - The MajorTOM Sentinel-2 RGB work stays on the `curious_and_bored` branch and is not extended. Its tile store is the starting point for the nine-band store.

## The recursion
### Implementation TBD 
In a second step, the paths of the wanderers in a given world are used to train a small Generative Adversarial Network (GAN). The conceptual move here is that the satellite image dataset is a model or world of Earth. A wanderer explores a subset of that model/world, creating its own model/world in the process (the autoencoders). The paths can be used to train a second model, the GAN, which turns the discrete tiles visited into a continuous latent space, yet another model (world) to chart a path through. A second generation of wanderers thus traverses the latent space, driven by intrinsic motivations. Their paths are then the training set for the next GAN, and so on.

### Generation one in the nine-band world
- **One base GAN, then one fine-tune per walk.** StyleGAN2 with 9-channel input. The base model trains on a random Major TOM sample, disjoint from the thread pools and from every walk. Each walk's fine-tune starts from it.
- **The packages:**
  - Curious fine-tunes train on the attended crops: native 10 m crops inside the grid cells that drove each choice (the top-k cells), weighted by crop novelty, exp(I/τ) at ESS 0.5 N (the G1 rule).
  - Null fine-tunes train on all native crops of their tiles, uniformly, subsampled to the curious package's N.
  - Package sizes are equal across conditions, and the kimg budget is identical for every fine-tune.
- **Resolution:** 256 px if the whole queue fits the time window at the measured speed, otherwise 128 px. The resolution and the kimg budgets are proposed to Moe, never fixed alone.
- **Read by the observer:** each GAN is read against its training package and against the base.
- The recursion beyond one generation, latent walks in the new GANs, operational metamers, the conditional GAN, an RGB-eyed control walker and rendering choices offered to the walker are out of scope for this build, and possible later.


## Research questions → evidence → chapters

**Main Question:** What models of the Earth do algorithms construct when they curate the computational planetary image by intrinsic motivation rather than by a task?

1. How do practices of moving without a predetermined destination, like wayfaring or the dérive, translate to an untasked, step-wise traversal of the planetary image, already cut into scenes, scan lines and tiles? *(Chapters 2 and 5.)*
   - Evidence: mostly theory. From the software: what the world offers at each step (offers available, seams), with either compass.
2. Which paths do algorithms driven by novelty, learning progress and boredom cut through the computational planetary image, and how much of their attention follows the terrain, how much the idiosyncrasies of their perception? *(Chapters 3, 6, 7 and 8.)*
   - Evidence:
     - interest decomposition (glance, grid, progress);
     - offer → choice against the Null;
     - the within-tile null;
     - quirk selection (cloud share, impossibility share, illegible share);
     - terrain covariates per cell;
     - the Dynamic World class profile of each walk, against the Null;
     - movement readouts (step lengths, returns, Tobler curve, clusters);
     - for the thread compass, the geographic spread of its steps against the geographic walks.
3. What do GANs trained recursively on these paths construct, and do their worlds drift across generations towards the planet or towards the apparatus, depending on whether paths are curated by whole places or by fragments, compared with a recursive loop without intrinsic motivation? *(Chapters 4, 7 and 8.)*
   - Evidence, for each GAN against its training package and against the base:
     - the class profile;
     - the illegible share and the legibility gap;
     - the cloud share;
     - the impossibility share, cross-tabulated against illegibility (the four quadrants);
     - the distance from the base: the change in class profile, and spectral statistics such as per-band Wasserstein distance and the 9 × 9 correlation matrix;
     - attended crops (curious) against all crops of the tiles (Null).
   - Later, with the recursion: drift across generations, and novelty-driven against random sampling in latent space.

Current thesis structure, subject to change:

1. Introduction
2. Ways and Maps
3. Abandoning Objectives: Novelty Search
4. Curating Models of Worlds
5. The Computational Planetary Image
6. Computational Sensing
7. Algorithmic Wanderers
8. Reading Paths
9. The Film
10. Discussion
11. Conclusion and Outlook

## Norms
- State dated predictions in `expectations.md` before every run. Report afterwards which ones were right and which wrong, and why. Predictions are drafted for Moe to sign off; none are added after he has seen any GAN data.
- Every claim has a control: at minimum the compass Null, and the schedule controls where relevant. Leads and results follow the existing rule (four seeds).
  - Two seeds give only a hint, and a hint is weak evidence. With no effect at all, both seeds fall outside the Null's two-seed range on the same side about 1 time in 3. Never call a hint a lead.
- Keep authored and emergent apart. Every finding says what was set by hand and what emerged. The premises:
  - the world and its cuts: Major TOM Core, L1C, one acquisition per cell, nine bands, Dynamic World's normalisation;
  - the eyes' scales, the glance/grid weight and the drive filter;
  - the radius rule, and its rank-shell form in the thread compass (shell edges calibrated on a pilot walk);
  - the fixed step budget;
  - the crop weighting: exp(I/τ) at ESS 0.5 N;
  - the base sample, the fine-tune kimg, and ADA geometric-only augmentation;
  - the observer itself: Dynamic World as archived, with the illegibility thresholds fixed on real data.
  - Artistic premises are not "fixed" or optimised away.
- Nothing in the walker may smuggle in an objective (no rewards for terrain, latitude, aesthetics, date).
- There is no clock: compare walkers at matching step counts.
- Metrics are proxies. Prefer an experiment that answers a research question over better calibration. Only calibrate when it blocks a research question.
- Dead ends and negative results are results. Report them as such.
- Traceability: every run has a config, seed, git tag and log entry. Results are reproducible from the repository.

## Constraints and caps
- Work will be done across a MacBook Pro and an NVIDIA GPU-powered PC. Any GAN model training should never be conducted on the MacBook Pro. When starting work, briefly check which device you are and work accordingly.
- The tile store's cache must be bounded (LRU eviction). The e12 factorial filled 16 GB on the Mac. Check free disk space before long runs.
- Disk on the PC: 500 GB – 1 TB free; check the actual figure first. Stop and ask if it is below what the queue needs with a 20 % margin.
- Record the GPU clock before any training (it changed during G5).
- Nothing long is started until Moe says go. The stop-and-ask list is in `notes/brief_nineband_build.md`, section 6.

## Report format and cadence
- Per experiment, the existing format: short version, tables, findings, against the predictions, for review. Plus one line per finding saying which research question and chapter it bears on.
- `STATE.md`, kept current: where the project stands in thesis terms, decisions taken and why, the next planned step.
- `CHANGELOG.md`: what changed, why this approach, what you expect.

## Milestones
Hand-in is currently 11 February 2027 (being clarified with my advisor). Plan towards that date until I say otherwise. Sequence, per `notes/brief_nineband_build.md`:

1. **The nine-band build** (2–3 days plus one repair cycle):
   - Day 1, world and observer: the nine-band tile store, the fetch speed measured, Dynamic World checked on real tiles, the readout function, thresholds fixed on real data (Gate 1);
   - Day 2, walker, thread compass, GAN: nine-band eyes, no time offer, the step budget, the thread compass, packages, the GAN code, smoke training at 128 and 256 px (Gate 2);
   - Day 3, end to end: 500-step walks in all four conditions, 50 kimg fine-tunes, the observer on their samples, the supervisor and the kill test.
2. **Go/no-go:** every gate passed, the kill test resumes, the chain runs end to end, the queue fits the window with a 4-day buffer. Before the queue: predictions drafted for sign-off, the build report (`notes/nineband_build_report.md`), `STATE.md` and `CHANGELOG.md`. Then wait for Moe's "go".
3. **The queue**, unattended for about two weeks, starting around 22 December 2026:
   1. the base GAN, with the geo walks alongside it if the GPU load allows;
   2. the thread walks;
   3. 8 fine-tunes;
   4. observer readouts.
4. **Readouts after the run:** each walk and each GAN against its training package and against the base, curious against Null, two seeds (hints).
