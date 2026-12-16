Rewritten by Claude Code at the end of every cycle. Last update: 2026-12-16, 17:03 (film sketches "rhyme chains" and "quad pace" from the e19 walks, renders copied to Touro; before that, 14:25: experiment 19b, the curious wanderer without chance (argmax), seeds 0–3, 232–236 scored; film sketch "rhymes"; before that, 13:04: experiment 19, seeds 1–3 added, 227–231 scored; before that, 09:56: experiment 19 read out: the wanderer in an embedding world, seed 0, curious and Null, 221–226 scored, `notes/19_embed/report.md`; before that, 2026-12-15, 21:45: experiment 18 read out: radius by direction, reinforce / diminish / zero, 24 walks, 216–220 scored, `notes/18_direction/report.md`; the tile cache moved to Touro; before that, 2026-12-15, 15:10: experiment 19 built: the wanderer in an embedding world, the pool fetch running on Touro, the map and two walks queued, `notes/brief_embedding_navigation.md`, predictions 221–226; before that, 2026-12-11, 20:00: experiment 17 read out, an LLM names the place and the wanderer chooses the image, curious against Null with Gemma held fixed, 211–215 scored, `notes/17_llm/report.md`; before that, 2026-12-09: experiments 14 and 15, 186–194 scored, `notes/14_mixed/report.md`; 2026-11-25: G1–G4 recursion and the upscaler reported in `notes/recursion_report.md`; G5 ended early; the GAN pipeline is halted for review).

# Where we are, in thesis terms
## RQ1:
How do practices of moving without a predetermined destination, like wayfaring or the dérive, translate to an untasked, step-wise traversal of the planetary image, already cut into scenes, scan lines and tiles?

- **The world** is the archive of one instrument, Landsat 1 (1972–78), with every acquisition of every cell, one product per date. It was rebuilt on the PC and proven identical to the Mac's world (`runs/landsat1/g1/world_check.md`).
- **The archive shapes the traversal:**
  - from mid-1974, only ~422,000 of 1.47 M cells are ever imaged again;
  - there is a winter gap from November 1976 to January 1977;
  - from April 1977 the green band is uncalibrated.
- **Under the thinned time offer (q = 0.10) the wanderers became movers** (`notes/gen1_report.md`): waits were 0.3 % of steps. Both walkers' clocks crossed the mission at the same pace, and each walk ended by `linger`.
- **The archive's Earth, year by year** (film sketch `film/sketches/rhymes.py --archive`, from the e19 pool; display, not a readout):
  - two thirds of the pool's (cell, date) pairs lie in North America;
  - from 1975 the archive contracts to North America plus a disk over southern Europe and North Africa, the shape of a ground station's range;
  - in 1977 only North America is left, olive-yellow with the uncalibrated green band.
- **"Far from its own time" is the archive,** not the walker: the closest-acquisition rule meets the coverage collapse after mid-1974. Curious and Null are alike.
- **Moving in a GAN's world** (`notes/gen1_latent_report.md`): positions are latents on a sphere and the compass is 8 offers in a random plane. The step is calibrated so that a step at α_min changes a tile's colour character as much, relative to a random jump, as a real 15 km step did: α_min 19.0° (curious) and 14.0° (null).
  - **Under "snapshot as time" waiting is a short opening phase:** four kept snapshots allow three waits; both walkers took all three and reached the last snapshot by step 130 and 276 of 9,999.
  - **The radius rule behaves as on the planet:** about half the steps at α_min, a fifth to a quarter as 90° boredom jumps.

## RQ2:
Which paths do algorithms driven by novelty, learning progress and boredom cut through the computational planetary image, and how much of their attention follows the terrain, how much the idiosyncrasies of their perception, and how much the artefacts of the instrument, where data and phenomenon come apart?

- **Generation 1:** three walks per condition; hints, not leads (`notes/gen1_report.md`).
  - **Clear over cloud** is the most consistent hint: curious choices have cloud 0.155 against 0.214 offered; the Null shows no gap.
  - **Waits for learning:** at curious waits the progress z is 0.91, against 0.41 at moves.
  - **The curious walker revisits less** and covers more cells per step.
  - **Interest at the choice:** glance 0.38, grid 0.35, progress 0.26.
- **What the weighting picks** (`notes/gen1_gan_report.md`):
  - The heaviest 64 tiles are an apparatus-heavy tail: more striped and cloudier, with fill ×4, night ×4 and more saturation flags.
  - The broader top 10 % is clear, slightly darker and striped.
- **In a GAN's world** (`notes/gen1_latent_report.md`; one walk each, a hint): the curious walker chooses more textured, more banded, redder offers and avoids the black green band; the Null shows no gap. "Clear over cloud" does not carry over as a white-share preference. Interest shares at the choice stay at the real proportions (0.38 / 0.33 / 0.29).
- **What holds the walkers in a GAN's world is the instrument's line structure** (`notes/gen3_gan_report.md`, finding 2; post hoc, G1 and G2 walks):
  - tile stripes correlate with interest (ρ +0.07 to +0.30);
  - striped tiles bring close offers about twice as often, in the Null as much as in the curious walker.
  - Set by hand: the radius rule and the eyes. Emerged: that stripes are what the eyes find interesting.

- **Experiment 13, edges of the archive** (`notes/13_edges/report.md`; e12 mission walks, 2 seeds per condition):
  - Following the edges where a scene ends is the world's doing: the Null does it as much, and edge share follows how far a walk travels. This is a negative result for the dry-run hint.
  - The curious walker's own part is a small lean toward edge tiles (1.11 × offered, 14 of 16 walks), which holds against brightness.
  - Three quarters of edges are scene boundaries within a pass, cut by one product per date.
  - 179, 180 and 183 wrong; 181 and 182 right; 185 (generation 1) open on the PC.

- **Experiments 14 and 15** (`notes/14_mixed/report.md`; e12 mission world, 1,000 steps, 4 seeds per condition, the current design's seeds 2–3 added):
  - **Mixed-distance offers (e14) give curiosity a shape the Null does not have** (a lead, 4 of 4):
    - it takes the two nearest of eight distances (15–2,000 km) on 38–44 % of steps, the Null on 25–26 %;
    - near offers are more novel than far ones only for the curious walker (+0.50 against −0.44 SD), because it has chosen novel ground and novelty clusters;
    - its cloud and brightness tastes double.
    - Post hoc: the more interesting its tile, the nearer its next step (ρ −0.10 to −0.24; Null about 0). This is the radius rule's logic, emerging without the rule.
  - **Places return only as short bursts** (5–11 steps); the long places of the current design are the radius rule's, in the Null too.
  - **The absolute yardstick (e15) collapses:** every offer is more novel than the held-out median, so the curious walker never leaves 15 km (99–100 % of steps). A negative result; the anchor, not the threshold, is the cause.
  - **The current design with four seeds:** no consistent sign in time at r_min; the curious walker has fewer places in 4 of 4 pairs, and longer ones (post hoc).
  - 186 wrong (curious) and right (Null); 187 partly right; 188 too thin; 189, 191 and 192 right; 190 and 193 wrong; 194 partly right.

- **Experiment 17, an LLM names the place, the wanderer chooses the image** (`notes/17_llm/report.md`; e12 mission world, 50 steps, 1,000 offers within 300 km of a centre Gemma 3 4B names under the curator prompt, seeing the kept images and a map; 4 seeds per condition; Gemma is not reproducible under Ollama on the Mac):
  - **Clear over cloud is the curious eye's, against an area-matched Null** (a lead, 4 of 4): cloud taken − offered −0.10 to −0.24 against −0.05 to +0.04. Quirky tiles 0.10–0.18 of what it takes against 0.27–0.35 offered; the Null takes them as offered.
  - **The newborn eye opens on void and glitch** (3–6 quirky tiles in steps 1–10 against 1–4; 3 of 4 pairs, one tie).
  - **Where the walks go is Gemma's:** the same canon of famous landscapes under both wanderers (Amazon, Congo, Sahara, Tibet, Greenland, Antarctica…), a tour then stays. The curator prompt, not the eye, makes it dwell (the one neutral-prompt walk: median jump 5,153 km).
  - **The eye may lengthen the stays through Gemma** (longest stay 8–21 against 5–9 steps): a hint, the ranges overlap.
  - **The Null's most striking sheets are the apparatus by place:** Falklands scan lines over cloud, Antarctic pastel stripes, each a random pick.
  - 211 and 212 wrong by the letter (direction right); 213, 214 and 215 wrong; 207 right; 210 right for cloud, stripes 3 of 4. The persona comparison (195–206) was dropped by Moe and not tested.

- **Experiment 18, radius by direction** (`notes/18_direction/report.md`; e12 mission world, 1,000 steps, 4 seeds per condition). The e14 ladder (15–2,000 km) is assigned to directions relative to the heading by the walker's habit: reinforce (most-taken nearest), diminish (most-taken farthest), zero (random).
  - **The rule shows only through the curious walker's taste for near offers, as a weak habit of direction** (repeat share reinforce 0.15–0.18 > zero 0.10–0.15 > diminish 0.08–0.10, 4 of 4 each way; the Null 0.12–0.15 everywhere). Reinforce above zero was stated: a lead, with a thin margin in one seed.
  - **The habit points back** (3 of 4): short turn-arounds at 15 km, not returns to the previous cell, and not explained by novelty by direction. In this world a step back shows the next acquisition.
  - **The walks look like e14's:** near share, places and straightness do not separate the rules. A negative result for "reinforce draws lines, diminish draws circles".
  - **Post hoc:** reinforce keeps the curious walker nearer home (reach 6,200–10,300 km against 11,800–16,300 under diminish); its moves lean slightly along the descending track (10 of 12 pairs above the Null).
  - **The Null is blind to the rule.**
  - 216 partly right; 217, 218 and 220 wrong (220 with the opposite sign); 219 right.

- **Experiment 19, the wanderer in an embedding world** (`notes/19_embed/report.md`; 300k random Landsat 1 tiles, no time; the map is a frozen glance autoencoder; the radius rule as an angle, α_min 22.7° and α_max 62.9° from real 15 km and 2,000 km steps; offers from the shell at α ± 25 %; seeds 0–3, 1,000 steps).
  - **The map has a dark half and a bright half, and both walkers stay in the dark one** (4 of 4 per condition): cloud and snow sit 140° from clear land and water, and the shell (at most 79°) seldom spans the gap. Cloud > 0.5 taken 0.001–0.09 against the pool's 0.35. The Null shares it: the map's and the shell rule's doing.
  - **The curious walker settles and chooses decisively** (a lead, 4 of 4): at α_min on 0.87–0.97 of steps (Null 0.54–0.79), best offer taken 0.64–0.71.
  - **Post hoc: the 1977 band is a basin the curious walker stays in** (seeds 1–3: 13 stays of 10+ steps, almost all at α_min, against 4 for the Null; the band's share is not consistently higher). In seed 2 it is the way into snow and cloud. Needs a stated test.
  - **Geography dissolves and dates scatter:** a step covers 3,500–5,700 km and 365–495 days.
  - **Not held:** seed 0's glance-dominated interest (seeds 1–3: glance 0.37–0.41, progress 0.21–0.24, like the Null) and "boredom is the only bridge".
  - 221, 225, 226, 227 and 231 right; 229 partly; 222, 228 and 230 wrong; 223 and 224 wrong with the opposite sign.
- **Experiment 19b, the curious wanderer without chance** (argmax; same world, seeds 0–3, paired with the softmax walks by seed):
  - **it leaves the dark half for the apparatus** (quirky share above its softmax pair in 4 of 4; seed 0 lives in cloud, snow and sand, seed 1 in the 1977 band);
  - **the band basin deepens** (3 of 4);
  - **greed makes boredom:** it is at α_min only 0.46–0.66 of steps (softmax 0.87–0.97), and the wider angles carry it across;
  - **seed 0's glance-led eye recurs:** an eye's temperament is set at birth (a hint);
  - 232 and 236 right; 233 wrong (the opposite sign); 234 and 235 wrong.

## RQ3:
What do GANs trained recursively on these paths construct, and do their worlds drift across generations towards the planet or towards the apparatus, depending on whether paths are curated by whole places or by fragments, compared with a recursive loop without intrinsic motivation?

- **Generation 1 GANs done** (`notes/gen1_gan_report.md`): 3,840 kimg each, healthy and not yet converged (FID curious 17.8, null 23.2, each against its own set).
  - **G1-curious covers its world less** than G1-null: recall 0.096 against 0.182 in 32 px space. The weighting does not explain the gap; the curious package is rougher and more varied within the tile.
  - **The apparatus survives selectively:**
    - banding along rows is kept or amplified;
    - fill and the black green band of 1977 are smoothed away (0.30 × and 0.11 × their training share);
    - curious keeps about 3 × more of the band than null does.
  - **Visual leads, not measured:** the extremes and some latent regions of curious run to flat band-yellow and scan-line texture; those of null run to fill-like black bars and magenta striping.
  - One path and one seed per condition; the era confound is small.
- **Generation 2 under way** (Moe, 2026-11-16; `notes/brief_g2.md`): G2-curious trained on the G1-curious latent walk (weighted at ESS 0.5 N: τ = 2.62, max/median 69), G2-null on the G1-null latent walk (unweighted). Packages built 13:30 (render check passed), datasets 13:35, tag g2-paths. Same rules as G1, 3,840 kimg, then fresh walkers in G2. Predictions 164–168 are dated before any G2 package.
  - About 1–3 % of each G2 package comes from the earlier G1 snapshots; the rest is the 3,840 kimg world.
- **Generation 2 GANs done** (`notes/gen2_gan_report.md`; one walk, GAN and seed per condition, so hints; the era confound of the G1 packages carries through).
  - **Each G2 learned its own world much more completely** (recall 0.53 and 0.65 against G1's 0.10 and 0.18).
  - **Coverage of the real G1 package rose for curious (0.098 → 0.171) and held for null.** No collapse by the hand-set rule.
  - **The colour spread across samples narrowed by 16–38 % in both**, while the distance between neighbouring samples did not fall.
  - **Banding rose in both loops** (curious 1.66 → 1.74, null 0.98 → 1.19); the 1977 green band thinned again in both. The Null's walk itself was 18 % rougher than its GAN's samples: the radius rule acts in the Null too.
  - **Visual lead:** at the far ends, G2-curious keeps scan lines; G2-null collapses into flat yellow, black and white fields.
  - Predictions 164, 165, 167 and 168 right; 166 wrong.
- **G2 latent walks** (`notes/gen2_latent_report.md`): the curious walker almost stopped getting bored (90° jumps 4.7 % against 25 % in G1). The Null's time path is fixed by its seed.
- **Generation 3 GANs done** (`notes/gen3_gan_report.md`; hints; the era confound carries through).
  - **Chromatic scan lines grow along both loops:** G3-curious is at 3.8 × the real G1 package, G3-null at 1.9 ×. This uses chroma_y, a post-hoc statistic; the old row roughness cannot see coloured, slanted lines.
  - **The apparatus grows in the walks, not mainly in the GANs:** packages are ×1.25–2.43 stripier than the GAN they were walked in, and GANs reproduce their package (×1.00–1.16).
  - **Both walkers linger on stripes, the Null included:** after a striped tile, offers are at α_min about twice as often. The Null's choice is uniform; its radius follows its own drive.
  - **Coverage of the real package rose again in both** (recall curious 0.18, null 0.22). The loops part in spacing: curious samples closer together (×0.89), null further apart (×1.32). No collapse.
  - **G3 latent walks** (`notes/gen3_latent_report.md`):
    - the curious walker no longer lingers on stripes (ρ with interest +0.04), while the Null still does (+0.19, walk tiles ×1.47 stripier than its GAN);
    - boredom jumps fell in both (3.2 % and 11.7 %);
    - 172 right for G3.
  - **By eye:** G3-curious is striped khaki relief with red vegetation almost gone; G3-null is a varied planet again (sea, vegetation, cloud) with flat yellow and white attractors, one copied almost exactly.
- **Generation 4 GANs done** (`notes/gen4_gan_report.md`; hints; era confound carries through).
  - **No collapse after four generations.** Recall against the real package stays above G1's in both loops.
  - **The null loop drifted:** its precision against the real package halved (0.53 → 0.24), down to the curious loop's level, which never moved (0.24–0.26). Colour spread narrowed in both, at every generation.
  - **Chromatic scan lines at G4:** 4.4 × the real package (curious) and 3.0 × (null). The curious walk stopped adding them after G3; the null walk did not.
  - **Predictions:** 169 wrong, 170 right, 171 wrong (null part); 172 right (`notes/gen4_latent_report.md`).
  - **G4 latent walks:** the Null walker too stopped lingering on stripes (one generation after curious). Neither walk now adds stripes; boredom jumps are down to a few per cent in both.
  - **The recursion as a whole** (`notes/recursion_report.md`): no collapse; the instrument's scan lines are what the recursion amplifies, mostly in the walks through the radius rule and in both walkers; the curious weighting accelerates but does not decide the direction.
  - **The Landsat 1 upscaler:** +5.4 dB median PSNR over bicubic on held-out cells. It sharpens the scan lines a sample has and does not invent them. Prediction 173 right.
  - **G5 started and was ended early** (Moe, 2026-11-24: "G5 at the same rules"; 2026-11-25: "end the generation", stop now, no readouts).
    - Training stopped at 2,252 kimg (curious) and 2,004 kimg (null).
    - No FID, readouts or latent walks. Predictions 174–178 are not scored.
    - The snapshots are kept; see `notes/brief_g2.md`, "Ended early".
  - **By eye:** G4-curious is grey-khaki under fine multicoloured scan lines, with a recurring teal lake with a red rim; G4-null is still more varied, but much stripier than G3-null.

# Decisions taken since the last update, and why
- **Moe, 2026-12-14/15 (experiment 18):** a third radius rule, set by the walker's history of directions, in two signs, with directions relative to the heading; run the brief. On 2026-12-15, after the batch stopped on low disk: delete the Time Machine local snapshots, then move the tile cache to Touro.
- **Mine, within that instruction:**
  - the e14 ladder assigned by rank of habit (α = 0.05), so every step offers the same distances and a zero condition in the same frame is the reference;
  - the heading is the bearing of arrival under this rule only;
  - the cache is a symlink (`data/landsat1/cache` → `/Volumes/Touro/MASat/landsat1_cache`), capped at 100 GB.
- **Moe, 2026-12-15 (experiment 19, embedding navigation):**
  - prototype on the Mac, data on Touro (the PC is out of reach);
  - the map is trained on Landsat 1 itself, with no time component;
  - about 300k random tiles, uniform over (cell, date) pairs;
  - the radius rule (not mixed distances);
  - 1,000 steps, one seed per condition first.
- **Mine, within that instruction:**
  - the map is the eyes' autoencoder on the glance, trained 20 epochs on CPU (reproducible);
  - α_min and α_max are the map's angles of a real 15 km step (same scene) and a real 2,000 km step (within 9 days);
  - the offers are drawn from the shell at α ± 25 %.
- **Moe, 2026-12-11 (experiment 17):**
  - run `notes/brief_landsat_llm.md` as a speed run: coordinates and novelty to the LLM, argmax with live eyes, 50 steps;
  - the artist-curator first, always: artistic results lead;
  - Mistral replaced by Gemma 3 4B, which sees the kept images ("let the model see"); then asked to cover the planet (the world task, a fixed 300 km area, a map);
  - the persona comparison dropped: Gemma and the curator prompt held fixed, curious against Null, because the thesis is about the algorithmic search, not the LLM.
- **Mine, within the run instruction:** offers scored in chunks of 125 and the LLM unloaded between replies, after scoring 1,000 offers at once made the Mac swap (12 GB → 3.7 GB; same argmax).
- **Moe, 2026-12-09:** `runs/` is sorted by world into `runs/landsat1/` and `runs/sentinel2/` (`scripts/sort_runs.py`), and the code paths on this branch follow it. Notes and reports keep their old paths as records.
- **Moe, 2026-11-14:**
  - latent walks in G1: fresh walkers with the same config, z-sphere calibrated, snapshot as time, queued to start on their own;
  - the step observer is colour character, not pixel layout.
- **Moe, 2026-11-16:** generation 2 only, then stop; 3,840 kimg; same rules as G1; "snapshot as time" in every generation.
- **Moe, 2026-11-25:** end G5 now, no readouts. The pipeline is halted (`halt` in `runs/landsat1/g1/pipeline_state.json`, plus a STOP file in the G5-curious run); the scheduled task stays enabled but does nothing.
- **Moe, 2026-11-24:** G5 at the same rules (a latent walk plus GAN training once more), queued after the upscaler.
- **Moe, 2026-11-17:** G3 and G4 at the same rules; the calibration keeps the real 15 km reference; the time rule stays; the Landsat 1 upscaler after the last generation; then stop for review (`notes/brief_g2.md`, extension).
- **Mine, within the run instruction:**
  - **The supervisor's job liveness was fixed** after a reused Windows pid killed one chunk (2026-11-14 19:14; resumed from its snapshot, no kimg lost).
  - **G2 inherits G1's measured budget and training mode** instead of re-measuring them: same architecture, size and GPU.
  - **The G2 package render check accepts at most 2 of 255 difference:** the walk rendered offers in batches, so re-rendering one at a time differs in the last bit.
  - **Faithful enlargement** is integer nearest neighbour; Lanczos is labelled display-only; no learned super-resolution (`notes/upscaling.md`).
  - **chroma_y added next to row roughness, post hoc (2026-11-21):** the old statistic was blind to what the images show. Predictions stated on row roughness are still scored on it.

# Waiting for Moe
- **Argmax as a temperament?** Without chance, the curious walker goes to the apparatus and gets bored more. Is the choice temperature a premise to vary (like the glance/grid weight), or does it stay at 0.5?
- **The rhyme films** (`film/sketches/rhyme_chains.py`, `quad_pace.py`; renders in `film/renders/` and on Touro, `/Volumes/Touro/MASat/film/renders/`): rhyme chains for curious seed 2 and argmax seed 1 (4:12 each); the four argmax walks in a 2 × 2 square, paced by each walker's drive (seed 0, the most bored, 4:00; seed 1, the band basin, 5:48). Which chains, which walks, and whether the drive pace is the one to keep.
- **The embedding world (e19): keep it, and with which map and shell?** The glance map splits the archive by brightness, and the shell rule confines a walk to the half it starts in (the clear one, from the night start tile). A different map (the grid, a foundation model) or an α_max that reaches further (a random pair, about 82°) would be a different world: a new stated test, not tuning. Seeds 1–3 are done; if kept as is: a stated test of the 1977 band as the curious walker's basin on seeds 4–7.
- **Radius by direction (e18): keep it as a premise?** It is weak: it acts only through the curious walker's taste for near offers, and the walks look like e14's. A stronger habit (a longer memory, or only the nearest rung by habit) would be tuning after seeing the walks and would need a new stated test. Post-hoc hints for seeds 4–7: diminish below zero in repeats, reinforce shortening reach, leaning along the track.
- **"The LLM picks the place, the wanderer picks the image": a premise to keep?** The eye's taste is clean against an area-matched Null, but "where" is Gemma's canon. If it continues: log Gemma's replies and replay them to the Null (isolates the eye, loses the loop), or more steps.
- **Mixed-distance offers as a premise of the wanderer?** It is the first design where the curious walker's movement differs from the Null's. If yes:
  - a stated test on seeds 4–7 of the interest-to-distance coupling and of the current design's longer places;
  - then the clock world.
- **The absolute yardstick:** drop it, or anchor it elsewhere (e.g. tiles at the walker's own distances)? Not tuned after seeing the walks.
- **The quirk observer on GAN samples** (prediction 154; findings 4–5 of the GAN report would be tested by it).
- **A random-sampling control for the Null loop?** The Null's latent walk is not a neutral sample of its GAN (G2 report, finding 4). G3 shows why: its radius follows its drive, and it lingers on stripes. Sampling each GAN at random would separate the walk's effect from the GAN's; a fixed-radius Null would isolate the radius rule.
- **chroma_y as a standing observer?** It was chosen after seeing the images. It should be stated before the G4 readouts (about Tuesday) if it is to count.
- **After G4:** whether to continue the recursion, and what the collapse flag (prediction 170) should be if this one is too strict or too loose.
- **Whether waiting matters enough to revisit q** for later generations of real walks.
- **The long phase** (predictions 140–142): finish or drop.
- **Snapshot as time beyond G2:** with four kept snapshots, waiting is over within the first 3 % of a latent walk. More snapshots, or another rule, if time should matter later.

# Backlog, in order
1. **Review with Moe** of `notes/recursion_report.md` and the decisions under "Waiting for Moe":
   - the Null control;
   - chroma_y or the quirk observer as a standing observer;
   - whether G5 should be resumed, read out at its current snapshots, or dropped.
2. **The near-copy** at G1-curious seed 411.
3. **Open checks of the research note:** the missing ~14k items, the L1GS offset distribution, impulse noise, 6-bit combs.

# Next milestone and its risk
- **Experiment 19 is done** (seed 0, 2026-12-16 09:47; seeds 1–3, 12:54; read out 13:04). The map, embedding and calibration are on Touro (`/Volumes/Touro/MASat/embed/`, with the pool's tile cache). Sheets: `runs/landsat1/e19_{curious,null}_s{0..3}/taken.jpg`, `runs/landsat1/e19_pool_random.jpg`. Nothing is running on the Mac.
- **Experiment 18 is done on the Mac** (2026-12-15 21:06). Ollama keeps `gemma3:4b` (3.4 GB).
- **The tile cache is on Touro** (since 2026-12-15 17:20): `data/landsat1/cache` is a symlink to `/Volumes/Touro/MASat/landsat1_cache` (about 25 GB). **Every Landsat 1 walk on the Mac now needs Touro mounted**; without it the symlink dangles and fetching fails. Reads are about 20–25 % slower than from the internal disk while e19 writes to Touro. Batch scripts other than `hikes_e18.sh` still cap the cache at 15–25 GB; raise their `CAP_GB` if they are rerun.
- **The run is stopped for review** (2026-11-25 20:00). Nothing is running on the GPU.
- **Risks:**
  - **The PC is not sorted yet.** After a pull, the pipeline and every G-script look for `runs/landsat1/g1/` and so on. Run `scripts/sort_runs.py` there (dry run first, then `--apply`) before anything else.
  - **`sentinel-9band` still writes to `runs/<phase>`.** Its pilot and smoke walks of 2026-12-09 are now in `runs/sentinel2/`; that branch needs the same path fix before it resumes them.
  - **The scheduled task `eo_hike_g1` is still enabled** (disabling it was denied from this session). Clearing `halt` would restart the pipeline at the next 15-minute trigger.
  - **The GPU clock changed during the G5 run** (from about 1,200 to 1,815 MHz since about 18:00 on 2026-11-25; cause unknown). Check it before any further training.
  - One path, one seed per condition: every comparison across generations is a hint.
