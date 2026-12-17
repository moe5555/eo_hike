# Changelog

Newest entry first. Each entry: date, what changed, why this approach, what you expect. Entries before 2026-11-12 are in `notes/CHANGELOG.md`.

## 2026-12-16: film sketches "rhyme chains" and "quad pace", from the e19 walks

- **What changed.**
  - `film/sketches/rhyme_chains.py` (Moe: "make a film of the rhyme chains"). A 4K film of an embedding walk. Left: the tile, 7 × nearest neighbour; at every step it dissolves into the tile taken. Right: the planet drawn only by the archive, where the step's great circle is drawn during the dissolve. The chain's earlier threads stay as embers, and a strip of the chain's tiles grows below.
    - A chain is 24 consecutive steps. By default the 6 windows with the highest summed rhyme strength (km / degrees in the map, the book's measure), in walk order; `--chains` picks them by hand.
    - Renders: curious seed 2 (4:12) and argmax seed 1.
  - `film/sketches/quad_pace.py` (Moe: "4 of the walks side-by-side, in a square… the argmax ones… some meaningful value of the walker to drive how fast the clips change"). The four e19b argmax walks in a 2 × 2 square (2160 px), every tile of all 1,000 steps, with hard cuts.
    - Each tile is held according to the walker's drive at that step (`drive_d`, the value the radius rule turns into the angle of the next offers): by its rank among all four walks' steps, 0.08–0.8 s on a log scale. The first 70 steps, before the drive starts, are a steady 0.25 s beat.
    - The walks keep their own clocks, and a finished walk fades. On screen: seed 0 4:00, seed 1 5:48, seed 2 5:33, seed 3 5:14.
  - The renders are copied to Touro (`/Volumes/Touro/MASat/film/renders/`, with the rest of `film/renders/`).
- **Why this approach.** The dissolve is the rhyme: two tiles the map holds near turn into each other, while the thread shows how far apart the planet puts them. For the pace, the drive is the walker's own measure of being held: it already decides on the planet how close the next offers are, so on screen it decides how long a tile stays. Set by hand: the layouts, the timings, the strength measure, K and N, the drive as the pace and its range. Emerged: the order of tiles, and the drive step by step (so each walk's rhythm and length on screen).
- **What I expect.** Nothing to score; display only. Visible: the band walk (seed 1) is the slowest and seed 0, the most bored, the quickest.

## 2026-12-16: experiment 19b, the curious wanderer without chance (argmax), read out; film sketch "rhymes" and the archive's Earth by year

- **What changed.**
  - `choice: argmax` in `agent/embed_walk.py`: a one-hot on the best offer, with the choice stream still drawn once, so each walk stays paired with its softmax seed. Config `configs/19_embed/e19_argmax.yaml`; `scripts/e19_seeds.sh` now takes a job list.
  - Four walks, seeds 0–3 (tag `e19b-start`, 13:11–14:16). Predictions 232–236 were committed before the option was built.
  - Report section "Experiment 19b" in `notes/19_embed/report.md`; readout, post-hoc and sheets include argmax.
  - `film/sketches/rhymes.py`, Moe's free task: "be creative, be free, do something unexpected". Renders in `film/renders/rhymes/`.
    - `rhyme_map.png`: the planet drawn only by the archive's 300k pool tiles in their own colour, with a walk's steps as great-circle threads between look-alike places.
    - `rhymes_book.png`: the 24 strongest rhymes, far apart on the planet and near in the map, as captioned diptychs.
    - `archive_years.png`: the archive's Earth year by year.
  - Rendered for e19 curious seeds 0–3 and Null seed 2.
  - Timestamps written wrong earlier today were corrected to the commit times (`25ce880`).
- **Why this approach.**
  - Argmax: Moe asked whether the curious wanderer should always take the most interesting offer. Pairing by seed isolates the choice rule.
  - Rhymes: in the embedding world every step joins two tiles that are alike in the map and far apart on the ground and in the mission. Drawing the steps back onto the planet shows what the map holds together.
  - Set by hand: the projection, the colours, the strength measure (km ÷ map angle) and n.
- **What I expect.**
  - Argmax leaves the dark half for the apparatus (236 right, 4 of 4) and deepens the 1977 band basin (232 right). It settles less, not more (233 wrong, the opposite sign): greed makes boredom, and the radius rule turns boredom into reach.
  - Seed 0's glance-led eye recurs under argmax, so an eye's temperament is set at its initialisation (a hint).
  - Seen in the archive renders:
    - two thirds of the pool's (cell, date) pairs lie in North America;
    - from 1975 the archive contracts to North America plus a disk over southern Europe and North Africa, the shape of a ground station's range;
    - in 1977 only North America is left, olive-yellow with the uncalibrated green band.

## 2026-12-16: experiment 19, seeds 1–3 (curious and Null), read out

- **What changed.**
  - Six walks, `scripts/e19_seeds.sh` (tag `e19-seeds-start`), 10:53–12:54. They were paused (SIGSTOP) for about 45 min while Moe needed the Mac for a Zoom call, then resumed with no walk lost.
  - Predictions 227–231, stated after seed 0 and before these walks (`5c2a7e0`), are scored.
  - `readout.py` and `posthoc.py` now cover every seed. `posthoc.py` adds the 1977 band (share, share at α_min, stays of 10+). `sheets.py` takes seeds.
  - Report section "Seeds 1–3" in `notes/19_embed/report.md`.
- **Why this approach.** Moe asked for seeds 1–3. The predictions turn seed 0's findings into tests. The band readout was added after seeing the sheets of seeds 1–3 and is labelled post hoc.
- **What I expect.** What stands:
  - the confinement to the dark half, in both walkers;
  - the curious walker's settling and decisiveness, a lead.

  What fell: seed 0's glance-dominated interest, and "boredom is the only bridge". Curious seed 2 walked into snow and cloud through the 1977 band.

  Post hoc: the curious walker stays in the band (13 stays of 10+ steps in seeds 1–3, against 4 for the Null). That needs a stated test on seeds 4–7 if the world is kept.

## 2026-12-16: experiment 19 read out (the wanderer in an embedding world, seed 0)

- **What changed.**
  - `notes/19_embed/report.md`, tables in `notes/19_embed/results/`. Predictions 221–226 scored.
  - `analysis/e19_embed/readout.py` (the brief's readouts), `posthoc.py` (the map's two halves, brightness, the stretches above α_min) and `sheets.py` (the 1,000 tiles of each walk and 1,000 random pool tiles, in `runs/`, git-ignored).
  - The queue ran on its own overnight. The first fetch had stopped at 180,552 of 298,601 tiles, and the follow-up fetch took the rest (20:27–01:15). Then glances, the map (20 epochs, validation MSE 0.0016), the embedding, the calibration (α_min 22.7°, α_max 62.9°) and quirks, then the curious and Null walks (08:59–09:47).
- **Why this approach.** The readouts are the brief's. The post-hoc checks were added after the walks showed cloud and quirk shares far below the pool's, to find out whether that was the eye, the neighbour count or the map's reach. The sheets come first because Moe reads the walks by eye.
- **What I expect.** The map splits clear land and water from cloud, snow and the 1977 band (140° apart), and the shell rule keeps both walks in the clear half. Boredom at α_max is the only way across, and both walks come back. The curious walker settles at α_min (86 % of steps) with interest carried by the glance (0.63). One seed: whether to keep this world, and with which map and shell, is Moe's decision before seeds 1–3.

## 2026-12-15: experiment 18 read out (radius by direction, 24 walks); the tile cache moved to Touro

- **What changed.**
  - `notes/18_direction/report.md`, tables in `notes/18_direction/results/`. Predictions 216–220 scored.
  - The batch stopped once at 15:42 with 13 GB free. The cache had stayed at its cap; the space went to swap (about 17 GB, with e19's 32-worker fetch running beside three walkers) and to hourly Time Machine snapshots holding the tiles LRU had evicted. Moe asked to delete the snapshots, then to move the cache to Touro.
  - `data/landsat1/cache` is now a symlink to `/Volumes/Touro/MASat/landsat1_cache` (24 GB, 93,852 files copied by rsync, then the internal copy deleted). Touro is excluded from Time Machine. `scripts/hikes_e18.sh` caps it at 100 GB. The three cut-off Null seed-2 walks were rerun from scratch; their partial copies are in `runs/landsat1/e18_partial/`.
- **Why this approach.** The readouts are the ones the brief stated. Two post-hoc tables (novelty by direction, back moves and A–B–A shuttles) were added to explain the backward habit. The cache holds no state, so moving it changes no walk.
- **What I expect.** The rule shows only through the curious walker's taste for near offers, as a weak habit of direction (finding 1, a lead for reinforce above zero) that points back (finding 2). The walks look like e14's (finding 3). Whether to keep the rule is Moe's decision. Reads from Touro are about 20–25 % slower while e19 writes there.

## 2026-12-15: experiment 19 built, the wanderer in an embedding world; the pool fetch started

- **What changed.**
  - `data/landsat1_embed.py` builds the world on Touro (`/Volumes/Touro/MASat/embed/`):
    - `sample`: 300,000 (cell, date) pairs uniform over the clock world's 31.8 M acquisitions, plus the start tile. That is 300,001 tiles, 222,096 cells, 112,142 scenes and 2,063 night tiles.
    - `fetch` reads them into a clock-store cache on Touro. The Mac's 28k scene metadata files are copied rather than asked for again.
    - `glances`, `train` (the eyes' ConvAE on 32 px glances, 20 epochs, CPU, seeded), `embed` (L2-normalised 64-d), `calibrate` (α_min and α_max, the map's grain, shell sizes) and `quirks`.
  - `agent/embed_walk.py`: the current design's two-eye compass walker, with the drive's radius mapped onto an angle in the map. The offers are 8 tiles drawn from the shell at that angle ± 25 %; latitude and longitude are logged only.
  - `configs/19_embed/e19_curious.yaml` and `e19_null.yaml` are the e12 current design and its Null, born on 479U_839L. `scripts/e19_run.sh` waits for the fetch, builds the map, waits for the e18 batch, then walks curious and Null for 1,000 steps at seed 0.
  - Spec in `notes/brief_embedding_navigation.md`; predictions 221–226.
- **Why this approach.** Moe, 2026-12-15:
  - prototype on the Mac and store on Touro, because the PC is out of reach;
  - a map trained on Landsat 1 itself, with no time component;
  - about 300k random tiles, sampled uniformly over pairs;
  - the radius rule (not mixed distances);
  - 1,000 steps and one seed per condition first.

  Set by hand: the glance as the map's view, the map's training, the calibration of α against a real 15 km and 2,000 km step, and the shell rule. Fetching ran at 5.4 tiles/s with 16 workers and 8.2 with 32 (no retries), so 32 were used.
- **What I expect.** The fetch takes about 8–9 h, alongside e18, whose walks so far show no dropped offers. The map and both walks follow on their own, about 1 h together once e18 is done. Predictions 221–226: geography dissolves, the eye's taste carries over, and the map has basins of the apparatus. Two 20-step smoke walks on a test map (2 epochs on the first 5,301 tiles) checked the code only; the test map was deleted.

## 2026-12-15: WRS passes, a still: the passes an e17 walk's tiles came from, the tiles on top

- **What changed.** `film/sketches/wrs_passes.py` draws one walk on the WRS-1 grid (plate carree, the grid of `wrs_wind.py`). For every tile it draws the whole pass the tile came from: all scenes the archive holds of that orbit (same path within 40 min, night passes included), as nominal 185 × 165 km footprints along the track. Overlapping passes darken, and the scene holding a tile is outlined. The 50 tiles are shown in the one view, pushed apart with leader lines to their cells. First render: e17 curious seed 0 (`runs/landsat1/e17_world_curator_s0`): 50 tiles, 41 scenes, 37 passes, 441 scenes. Output in `film/renders/wrs_passes/` (git-ignored).
- **Why this approach.** Moe, 2026-12-15: a walk from the many-offer LLM experiment, with its passes on a WRS visualisation and the images on top. Seed 0 because it reaches the most 30° boxes (19). The footprints are nominal rather than the products' north-up boxes, because those boxes hold fill around the image. Set by hand: the projection, the footprint size, the 40 min pass window, and the layout.
- **Added the same day: `--look night`** (Moe: "night mode… passes almost look painted… the WRS grid, white, more prominent"). On a dark ground the white grid has larger dots and brighter, wider dashes.
  - Each pass is laid down as one brush stroke within its footprints: bristle streaks along the track, dry-brush gaps, a ragged rounded rim and a lighter ridge where it thins.
  - Each pass has its own pigment, an identity and not data, and they are painted in the order the walk reached them.
  - Streaks are computed in oblique track coordinates, so they follow the track near the poles too.
  - Output: `wrs_passes_night.png`. Grid lines now also break at jumps over 8°: one bad median centre had drawn a line from Siberia to Australia.
- **What I expect.** Nothing to score. Something it shows, not tested: Gemma's "Falkland Islands" centres for steps 23–27 lie at 54–56° N, 56–65° W (Labrador), so the scan-line tiles of that stay are Labrador, not the Falklands.

## 2026-12-14: film sketches in `film/sketches/`, renders in `film/renders/`

- **What changed.** Film code is gathered in `film/sketches/`, apart from the experiments: `scripts/film_drive.py` and the WRS wind scripts moved there, and every sketch writes to `film/renders/<sketch>/<run>/` (git-ignored, with `inspiration/`). New sketches, all look tests on dry-run curious `w002` or e14 curious s0:
  - `options_view.py`, `options_pick.py`, `options_lines.py`: the current tile with its eight compass offers and the time offer, the pick as a camera move, and the offers as horizontal lines only;
  - `still_4k.py`: a 4K still of one pass at the archive's own 60 m pixels;
  - `walk_4k.py`, `walk_4k_offers.py`, `walk_4k_space.py`: a stretch of a walk in 4K at 60 m, the walker's tile lit inside its dimmed scene, then with the offers on a ring at their true bearing, then the plane tilted and turning in space.
- **Why this approach.** Sketches for the film are not experiments: they read the logs and change nothing in the walker. Renders are large and stay outside git. Set by hand: every layout, timing and motion.
- **What I expect.** Nothing to score.

## 2026-12-14: fade and buzz together, a sketch

- **What changed.** `film/sketches/fade_buzz.py` combines the two sketches below: the novelty crossfade, with both images' scan lines buzzing throughout. Dry-run curious `w002`, steps 1000–1004, 32 s, in `film/renders/`.
- **Why this approach.** Moe, 2026-12-14, a combination clip. Each image keeps its own lines and noise while it dissolves in or out. Set by hand: everything both sketches set.
- **What I expect.** A look test only. With 15 km steps, consecutive tiles share line colours and slope, so the hand-over reads more through the ground than through the lines.
- **Added the same day: `--look bloom`** (Moe: "less pixelated, edges fuzzy and lit up, like Begotten"). The image is enlarged ×3 (768 px) on a 1024 px frame. Toward the frame's edge it softens, its own light spills into the margin as a flickering glow, highlights bloom, and mono grain is added. All of this is display only, applied after the image is made.

## 2026-12-14: artefact buzz, a sketch: the scan lines animated, the rest of the image still (an experiment, not the film)

- **What changed.** `film/sketches/artefact_buzz.py` splits the walker's 256 px view into a base (the vertical 5 px median) and a residual (the lines), weighted softly by how far each pixel deviates. Each scan line is the unit: the tile's line slope is found per tile and every pixel is given its native line. Only the weighted residual moves, in four animations:
  - **buzz:** gain flicker per line;
  - **hue:** each line's colour rotates around grey;
  - **crawl:** the dashes slide along their line;
  - **sweep:** a west-to-east front makes the lines flare, after the MSS mirror.
  
  The prototype covers dry-run curious `w002`, steps 1000, 1296 and 1535 (one tile with distinct lines, two of the stripiest), in `film/renders/` (git-ignored).
- **Why this approach.** Moe, 2026-12-14: the lines buzzing, for the film. Moving only the residual keeps every other pixel as stored, and the identity transform gives back the view exactly. Per-blob tracks were tried first: on heavily striped tiles they merged into one blob, so every line moved in unison. The mask is the film's, measured on the rendered view, not the quirk measure of the logs. Set by hand: all of it except the tiles.
- **What I expect.** It reads best on tiles with distinct lines. On the stripiest tiles the residual also catches real texture, so some ground moves with the lines.

## 2026-12-14: novelty fade, a sketch: images fade in by their own novelty map (an experiment, not the film)

- **What changed.** `film/sketches/novelty_fade.py` renders a stretch of a walk as an mp4. Each image appears pixel by pixel, in the order of the grid eye's logged crop novelty at that step (`crops.parquet`, 4 × 4, normalised within the tile): the most novel crop first, the least novel last. There are two modes: a cut to black between images, and a crossfade where the next image dissolves over the last one in its own order. The prototype covers dry-run curious `w002`, steps 1000–1009, in `film/renders/` (git-ignored).
- **Why this approach.** Moe, 2026-12-14: novelty controls the fade itself, not a heatmap overlay. Only the grid novelty has a per-crop map; interest, progress and glance novelty are tile-level. Set by hand: the order in time (the walker sees all 16 crops at once and has no gaze), the normalisation within the tile, the soft interpolation, and the timings.
- **What I expect.** The cut-to-black version shows the map clearly. In the crossfade, neighbouring 15 km tiles look alike, so the order shows less.

## 2026-12-15: experiment 18 built and started, radius by direction (reinforce, diminish, zero)

- **What changed.**
  - `agent/compass.py`: `Habit` (p over the eight slots relative to the heading, α = 0.05; the ladder assigned by rank) and `final_bearing`.
  - `agent/walk.py`, `radius_mode: direction` with `direction_gain` (+1, −1, 0) and `direction_alpha`. It needs `compass_frame: heading`, and under it the heading is the bearing of arrival. A move feeds the habit only if the compass was not turned and no fallback was used. The first move has no heading, so it is not counted. Per step, the log carries `dir_slot`, `dir_counted`, `dir_p0–7` (the habit that set this step's radii) and `dir_r0–7`. Other modes are unchanged.
  - `configs/18_direction/` (six configs, each e14 with three changes) and `scripts/hikes_e18.sh` (24 walks, seed by seed, curious first, cache capped at 25 GB).
  - Brief: ties and the zero order are drawn from the stream `mix`, not `compass`.
- **Why this approach.** As in the brief. Two 70-step smoke walks (`smoke_e18_*_s0`, reinforce curious and diminish Null) checked that radii follow the habit's rank on every step after the warm-up (19 of 19 in each).
- **What I expect.** Predictions 216–220. Seen in the smoke walk and not acted on: in the warm-up, the curious walker's most-taken slot was back (p 0.22). Under `revisit_next`, back is the previous cell at its next acquisition, a new image, not known ground as 217 and 218 assume.

## 2026-12-14: brief for experiment 18, radius by direction (reinforce and diminish)

- **What changed.** `notes/brief_direction_rule.md` and predictions 216–220 (`notes/06_characters/expectations.md`). No code yet.
- **Why this approach.** Moe, 2026-12-14: a radius rule set by the walker's history of directions, relative to its heading. It reuses the e14 ladder, so every step offers the same eight distances and only their assignment to directions changes. A zero-gain condition in the same heading frame is the reference for both signs.
- **What I expect.** Reinforce turns the curious walker's taste for near, novel ground into a forward habit; diminish pushes it outward. The Null should be blind to the rule (216–219). Track alignment is a low-confidence guess (220).

## 2026-12-11: experiment 17 read out, curious against Null with Gemma held fixed (4 seeds each)

- **What changed.** No code in the walker. `analysis/e17/compare.py` (the per-walk readout) and `notes/17_llm/report.md`. Predictions 211–215 scored, plus 195, 207 and 210 where the walks bear on them.
- **Why this approach.** The comparison Moe asked for: Gemma and the curator prompt as part of the world, the wanderer's choice within each area as the variable. Four seeds per condition, so the cloud gap can count as a lead.
- **What I expect.** Nothing new is running. Finding 1 (clear over cloud, 4 of 4 against an area-matched Null) is the one lead; the eye's effect on where Gemma sends it is a hint. Whether "an LLM picks the place, the wanderer picks the image" stays a premise is Moe's decision.

## 2026-12-11: experiment 17, curious against Null with Gemma held fixed

- **What changed.**
  - `agent/llm_walk.py`, `choice: uniform`: the Null takes one of the area's offers at random (stream `choice`). Its eyes still score, train and remember, and Gemma is told the Null's area novelty. `I_rank` (the taken offer's rank in interest) and `choice` are now logged per step.
  - `configs/17_llm/e17_world_null.yaml` is `e17_world` with the uniform choice. The prompt is word for word the same, so Gemma does not know which wanderer it steers.
  - `scripts/e17_null_run.sh` runs the Null's curator seeds 0–1, then seeds 2–3 of both conditions: 4 against 4.
  - The prompt comparison is dropped: the geographer, media-archaeologist and random-area walks were not run. The random-area walk was stopped at step 2 and deleted. The curator seeds 0–1 and the neutral seed 0 stay as records.
- **Why this approach.** Moe, 2026-12-11: the thesis is about the algorithmic search, not the LLM. Holding Gemma and its prompt fixed makes it part of the world, and the comparison isolates the wanderer's choice within each area, plus whatever the loop through Gemma carries into the path.
- **What I expect.** Predictions 211–215: the void-and-glitch opening and the taste against cloud are the curious eye's; the dwelling and Antarctica are Gemma's and the curator's, so the Null shares them. Gemma is not strictly reproducible under Ollama on the Mac (the same prompt and seed gave a different first area), so seeds fix the wanderer, not the LLM.

## 2026-12-11: experiment 17, the world task: Gemma is asked to cover the planet, and shown a map

- **What changed.**
  - `agent/llm_walk.py`, `llm_task: world` (`TASK_WORLD`). The task text states the aim: a collection covering the whole planet, each step somewhere new, low novelty meaning go somewhere very different. The area is a fixed circle (`area_radius_km: 300`, the random picker uses it too), so the LLM names only a centre and the place's name. It sees two images: a map of the archive (grey where Landsat 1 has cells, red circles for its areas, the newest yellow), saved as `<run>/seen/map_XX.jpg`, and the sheet of the last 9 kept images.
  - `configs/17_llm/e17_world.yaml`: Gemma 3 4B as `e17_vlm`, plus the above. The queue runs with `scripts/e17_run.sh e17_world`, the artist-curator first.
  - The `e17_vlm` curator walks (seeds 0 and 1, complete) stay as records. Gemma named 15 km, the first number in the prompt, at every step: 7–8 offers instead of 1,000. As a by-product they show the walker following the first scene's edge and watching one cell through the seasons (August–December 1972).
- **Why this approach.** Moe, 2026-12-11: Gemma should want new locations and images that cover the planet. A fixed radius removes the number it anchored on; the map shows what is unexplored, which text alone did not. In a 10-step test with 100 offers it went Ruhr, Iceland, Kamchatka, Amazon, Patagonia, Tibet, Sahara, Namibia, Atacama, Atacama. Set by hand: the aim, the radius, the map, the place name.
- **What I expect.** Predictions 207–210: wide coverage, a canon of famous landscapes, captions that read the place rather than the image, and the eye's taste unchanged. A walk will take about an hour: fetching 1,000 cells in a new area each step is the bottleneck.

## 2026-12-11: experiment 17, seeing: Gemma 3 4B replaces Mistral and sees the images the wanderer kept

- **What changed.**
  - `agent/llm_walk.py`: `llm_images: k` shows the LLM the last k images kept, as a 3 × 3 JPEG sheet in the walker's own false colour, labelled by step, newest outlined (`seen_sheet`). The sheets are saved in `<run>/seen/`. The LLM also answers `seen`, one sentence on what it sees in the newest image. With `llm_images: 0` the prompt is the blind one, word for word.
  - `configs/17_llm/e17_vlm.yaml`: Gemma 3 4B (`gemma3:4b`, Ollama), `llm_images: 9`. `scripts/e17_run.sh` takes the config as its argument (default `e17_vlm`); the order is unchanged, the artist-curator first.
  - The blind Mistral walks stay as records: curator seed 0 complete, seed 1 stopped at step 30.
- **Why this approach.** Moe, 2026-12-11: "use one of the lightweight Gemma multimodal models and get rid of Mistral. Let the model see." The blind curator's choices were the eye's alone: Mistral never left the Dakotas, and its reasons spoke of novelty, not art (4 of 50). Set by hand, in addition: the sheet, its 9 images, the false-colour sentence and the `seen` field.
- **What I expect.** Predictions 202–206 (`notes/06_characters/expectations.md`): Gemma moves the wanderer farther, its reasons speak the lens and name the artefacts it sees, but what the wanderer takes in an area stays the eye's. Learning progress will not keep the stripes out. In the blind walk, learning progress alone would have taken a striped tile 57 % of the time from step 7, novelty alone 36 %. The banding is regular, so it is learnable within a tile, and the probe rewards it.

## 2026-12-11: experiment 17, an LLM names the area and the wanderer takes the most novel of 1,000 images

- **What changed.**
  - `agent/llm_walk.py` and `configs/17_llm/e17_llm.yaml`, after `notes/brief_landsat_llm.md`. Each step an LLM (Mistral 7B via Ollama, local) names an area (centre and radius, clamped to 15–2,000 km). Up to 1,000 cells are drawn from it, each at its next acquisition in the e12 mission world. The e14 eyes score them, the wanderer takes the argmax of interest, and the area's mean interest goes back to the LLM.
  - Five conditions: the brief's three personas, a neutral prompt, and a random area picker (no LLM). 50 steps, seeds 0–1, born on 479U_839L. `scripts/e17_run.sh` runs all ten in sequence: the artist-curator first (seeds 0 and 1; Moe: artistic results come first), then its seed-0 controls (neutral, random), then the other lenses and the rest of seed 1.
  - The LLM sees coordinates, dates and the area's novelty only: never pixels or quirks. Every offer is logged with its quirks (`candidates.parquet`), and every prompt and reply in `llm.jsonl`.
  - The cache cap (25 GB, LRU) is enforced after every step: 1,000 offers a step would otherwise fill the disk.
  - The brief's media-archaeologist prompt begins "You are a geographer"; read as a typo.
  - **Memory fix after the first launch.** Scoring 1,000 offers at once took the walker to 12 GB on the 17 GB Mac, and with Mistral resident (4.7 GB) the machine swapped. The offers are now scored in chunks of 125 (`score_chunked`), with the running norms applied once to the whole set, so the choice is unchanged (tested: interest within 0.0005, same argmax). Ollama unloads Mistral after each reply (`llm_keep_alive: 0`). The walker now peaks at about 3.7 GB. The curator's seed-0 walk was restarted from step 0.
- **Why this approach.** Moe's decisions of 2026-12-11: coordinates and novelty to the LLM, argmax with live eyes, the random and neutral controls, 50 steps and 2 seeds as a speed run. Set by hand: the prompts, the feedback, the LLM's temperature (0.7), 1,000 offers, argmax, the clamp, the length. An LLM with a persona is a task by definition: this is the contrast to intrinsic motivation, not a new wanderer.
- **What I expect.** Predictions 195–201 (`notes/06_characters/expectations.md`). Chiefly: argmax over 1,000 lands on the apparatus (fill, cloud, night), and the lens changes where the wanderer goes but not what it takes. Two seeds: hints only. Fetching, not the LLM, sets the pace: about 12.6 cells/s, so roughly 80 s a step and 10–12 h for all ten walks.

## 2026-12-10: WRS wind, a sketch film of one walk on the WRS-1 grid (an experiment, not the film)

- **What changed.**
  - `analysis/landsat1/wrs_wind_prep.py` writes the nir08 grey of every image of a walk beside the run (`<run>/wrs_wind/greys.npz`). The grey is the one view's nir08 channel: its tone, its stretch, fill black. 2,417 of w002's 2,443 tiles had been evicted by the cache cap and were fetched again.
  - `analysis/landsat1/wrs_wind.py` renders `runs/landsat1/dryrun/curious/w002/wrs_wind/wrs_wind.mp4`: 30 s, 1920 × 1080, greys only.
    - **The coordinates.** WRS-1 in plate carrée, after `inspiration/Fig2.04`, built from the archive's own scenes rather than a reference grid: a dot at each day path/row centre (descending rows 1–125), and every fifth path and row dashed and numbered.
    - **The wind.** The path dashes march along the descending track, and the grid sways in a smooth divergence-free field. Streaks ride the field, and the walker's head stirs it.
    - **The walker.** Its path as a line, with moves over 300 km dotted and waits as rings. At each step a 44 px tile appears, drawn as a line screen after Hugh Scott-Douglas. It drifts with the wind, holds for 0.6 s and dissolves over 2 s. Labels show lat, lon, the tile's date and n.
- **Why this approach.** Moe asked for a visualisation of the path on WRS-1 (2026-12-10). The pace is constant ("monotemporal") for now; timing by date gap comes later. Set by hand: the grey levels of the line screen, the wind field, the drift, the pace (100 steps/s) and n = (w_glance z_glance + w_grid z_grid) / (w_glance + w_grid), which leaves learning progress out.
- **What I expect.** Nothing to score: a viewing experiment.
- **Moved 2026-12-14** to `film/sketches/wrs_wind_prep.py` and `film/sketches/wrs_wind.py`; greys and film now go to `film/renders/wrs_wind/<run>/`.

## 2026-12-10: the walker's memory space in the viewer (`log_space`), and one walk re-run with it

- **What changed.**
  - `log_space: N` (`agent/eyes.py`, `agent/walk.py`). Around every training step, all remembered glances go through the glance network, before training and after the new tile is remembered. The log records how far this one step moved each memory in the 64-d space (unit-normalised, as novelty measures distance) and how its reconstruction error changed. Every N steps it also takes a snapshot of all memories. It uses no gradients, draws no random numbers and changes no state.
  - `e14_l1_two_top4_mixed_space_s0` re-runs e14 curious seed 0 with `log_space: 25`. It is identical to the original walk: the same 1,000 tiles and the same novelty at every step.
  - `analysis/e12/space.py` adds a viewer card: the glance memory in 3D (drag to turn, scroll to zoom).
    - Two layouts: t-SNE per snapshot, each started from the previous layout (default), and PCA aligned to the final space.
    - Colour by step, by this step's footprint (how far it moved each memory), by its effect on each memory's error, or by novelty.
    - A full view in which each new image appears, flies to its place, and the space answers.
- **Why this approach.** Moe asked to see the embedding space and where an update acts. A training step changes weights, which have no place in the latent space. What the latent space can show is the step's footprint: how far it moved each memory and how it changed each memory's error.
- **What came out (post hoc, one walk).**
  - The glance space is close to two-dimensional at step 50 (99 % of variance in 2 components). By step 1,000 it takes 19 dimensions to hold 90 %.
  - Three PCA components keep 40 % of the variance but only 18 % of each memory's 10 nearest neighbours. t-SNE keeps 41 % (chance 1 %).
  - The footprint of one step is nearly global. The 10 memories nearest the new tile move 1.14 × as far as the median memory (ρ −0.14 between distance and displacement).
- **What I expect.** Nothing to score: a viewing tool, not an experiment.

## 2026-12-10: experiment 16 set up (mixed-distance offers on the clock world, with the time offer); smoke walk only

- **What changed.**
  - `configs/16_mixed_clock/curious.yaml` and `null.yaml`: the generation-1 configs with only `radius_mode: mixed` changed. The clock, the thinned time offer (q = 0.10), lingering, the end rule and the start list are unchanged. No code change was needed: the mixed offers and the clock branch of `agent/walk.py` combine.
  - A smoke walk (`runs/landsat1/smoke16/curious/w002`, 150 steps, start cell 2): the time offer came through on 15 steps and was taken 5 times. A wait is logged with `jump_type` time and `r_km` NaN (0 km). All eight distances were taken after the warm-up.
  - Far targets on sea or on cells with no acquisition are dropped, so only 40 of 99 steps after warm-up had all eight distances.
  - The viewer's montage got a seek bar.
- **Why this approach.** Experiments 14 and 15 ran on the e12 mission world, which has no clock and no time offer. Mixed offers were the first design to separate the curious walker from the Null (`notes/14_mixed/report.md`). Moe asked for the time offer back, which means the clock world of generation 1.
- **What I expect.** Nothing run yet. Predictions come before the walks, once Moe has set the scale (seeds, Mac or PC).

## 2026-12-09, late evening: experiments 14 and 15 read out (186–194 scored)

- **What changed.**
  - The batch finished at 22:30: 20 walks, none failed, 43 GB free.
  - `analysis/e14_mixed/readout.py` was fixed and extended:
    - "near" is cut at 30.5 km, so the mixed slot of 30.2 km counts as the "30 km" of prediction 186;
    - post-hoc columns: places under shuffling, P(near after near), the correlation of the drive with the next distance, brightness coverage;
    - a per-distance novelty table (`mixed_slot_novelty.csv`).
  - `analysis/e14_mixed/fill_images.py` refetched the 31,967 offered tiles that the 15 GB cache cap had evicted during the batch. Without them, brightness (189) was read on a subset.
  - Report: `notes/14_mixed/report.md` (e15 points there).
- **Why this approach.** One report for both experiments, since prediction 194 compares all three designs on the same eight seed pairs.
- **What came out.**
  - **Mixed offers give curiosity a shape the Null does not have:**
    - near steps on 38–44 % of steps against 25–26 %;
    - near offers more novel than far ones only for the walker that chose its ground (+0.50 against −0.44 SD);
    - (post hoc) interest pulls the next step closer without a rule;
    - stronger cloud and brightness tastes.
  - Places come back only as short bursts.
  - **The absolute yardstick collapses:** every offer is more novel than the held-out median, so the curious walker never leaves 15 km.
  - **Current design with four seeds:** the curious walker has fewer and longer places in 4 of 4 pairs.
  - 186 wrong (curious) and right (Null); 187 partly; 188 thin; 189, 191 and 192 right; 190 and 193 wrong; 194 partly.
- **What I expect.** A stated test of the interest-to-distance coupling and of the longer places on seeds 4–7, if Moe wants mixed offers pursued. The yardstick needs a decision, not a tune.

## 2026-12-09, evening: experiments 14 (mixed-distance offers) and 15 (absolute yardstick) set up and started

- **What changed.**
  - `radius_mode: mixed` (`agent/walk.py`, `agent/compass.py`): each step one offer at each of eight radii, log-spaced from 15 to 2,000 km, in a fresh order over the bearings (new random stream `mix`, appended). The drive is logged but sets nothing; the radius of the offer taken is `r_km`, each offer's radius `slot_km`.
  - `drive_signal: novelty_abs` with `drive_norm: raw`: the drive is the short average of log(novelty of the chosen tile / median novelty of the 200 held-out tiles). The held-out novelty comes from `TwoEye.novelty_raw`, which touches no norm, memory or random stream, and is refreshed every 25 steps. r_max at d ≤ −ln 2.
  - Configs in `configs/14_mixed/` and `configs/15_absolute/`: the e12 mission configs with only these keys changed.
  - Batch `scripts/hikes_e14.sh`:
    - e14 curious and Null, seeds 0–3;
    - the current design's new seeds 2–3;
    - then e15, seeds 0–3.
    - Three walkers side by side, cache capped at 15 GB.
  - Readout `analysis/e14_mixed/readout.py`. Predictions 186–194 committed first (`86a4cf2`).
- **Checks.**
  - The smoke walk `e14_smoke_mixed_s0` matches `e12_l1_two_top4_s0` exactly through step 50, then offers all eight radii.
  - In `e15_smoke_abs_s0` the yardstick fills in, the drive swings either side of zero and the rule answers.
  - The tests pass.
- **Why this approach.** The diagnosis: the curious walker's choice works (best offer taken 4 × chance), but it only chooses among similar neighbours. The large shape of a walk comes from the radius rule, keyed to a self-normalised drive that gives the Null the same rhythm.
  - e14 hands the distance to the choice.
  - e15 keeps the rule but measures the drive against the world.
  - Both replace hand-set premises (the radius rule, the self-normalised drive), as Moe decided.
- **What I expect.** See 186–194. The batch takes about 4–5 h.

## 2026-12-09, evening: experiment 13, edges of the archive (offline readout; 179–184 scored)

- **What changed.**
  - Predictions 179–185 were written and committed (`6e2bad0`) before the readout.
  - `analysis/e13_edges/readout.py` reads edge share, edge runs, a conditional logit of fill against brightness, the top crop on edge tiles, and the side of the fill. It ran on the e12 mission walks (the test) and the dry runs (the source of the hypothesis).
  - Report: `notes/13_edges/report.md`; tables in `notes/13_edges/results/`.
- **Why this approach.** The dry runs suggested the curious walker follows the edges of the archive, a pattern the Null never showed. The e12 walks exist, were never read for edges, and include a Null, so they test the idea without new walks.
- **What came out.**
  - Following edges is the world's doing: a Null walk ran 171 steps along edges, and edge share follows how far a walk travels.
  - What is the curious walker's own is a small, steady lean toward edge tiles: 1.11 × the offered share in 14 of 16 walks, and the fill coefficient +0.091 with brightness held (Null +0.007).
  - 179 and 180 wrong, 181 and 182 right, 183 wrong.
- **What I expect.** Generation 1 on the PC (185) shows the lean in all three start-cell pairs, and edge runs again in both walkers.

## 2026-12-09: runs/ sorted by world (Moe)

- **What changed.**
  - `runs/` now has two folders: `runs/landsat1/` holds the Landsat 1 mission and the single 1972 pass (e10, e12, e12_l1, the v2 dry runs, long, test, smoke, and on the PC g1–g5, gen1 and upscaler). `runs/sentinel2/` holds the Major TOM Sentinel-2 work (h2910, h0111, e08, e09, global, ddpm, the baselines) and the nine-band walks of `sentinel-9band` (pilot, smoke). On the Mac: 47 entries in landsat1, 316 in sentinel2, none left over.
  - `runs/smoke` held walks from both worlds and was split condition by condition: curious and null of 2026-11-12 went to landsat1, geo_* and thread_* of 2026-12-09 to sentinel2.
  - `scripts/sort_runs.py` does the sort. It reads the world from each run's `config.yaml` and falls back to name rules. Without `--apply` it only prints.
  - The run paths in 68 scripts on this branch were rewritten to the new folders. `agent/walk.py` picks the folder from the config's world (`runs_of`). Cache pin names are unchanged. Tests: 28 run, OK (8 skipped, which need real walks).
- **Why this approach.** Moe chose to move the runs and fix the code paths, not to keep links or a sorted view. The single pass sits with Landsat 1 because it is Landsat 1 imagery, and e12 ran both worlds side by side. Notes, reports and the package manifests keep the paths as they were written: they are records, and no code reads them.
- **What I expect.**
  - **The PC breaks until it is sorted too.** After a pull, `scripts/g1_pipeline.py` looks for `runs/landsat1/g1/`. Run `python scripts/sort_runs.py`, check the list, then `--apply`, before the scheduled task fires again. The pipeline is halted, so nothing should start in the meantime.
  - **`sentinel-9band` still writes to `runs/<phase>`** (`agent/walk9.py`, `scripts/nineband_walks.py`). Its pilot and smoke walks are now in `runs/sentinel2/`; that branch needs the same fix before it resumes them.

## 2026-11-25, evening: G5 ended early (Moe); pipeline halted for review

- **What changed.**
  - On Moe's decision ("end the generation", stop now, no readouts) G5 training was stopped:
    1. the supervisor stop file;
    2. `halt` in `runs/g1/pipeline_state.json`;
    3. `runs/g5/gan/curious/STOP`.
  - G5-curious stopped cleanly at 2,252 kimg; G5-null's last snapshot is 2,004 kimg.
  - Recorded in `notes/brief_g2.md` ("Ended early"), the predictions file, STATE and the digest.
- **Why this approach.** The graceful mechanisms leave a final snapshot and no half-written state. The `halt` keeps the still-enabled scheduled task from restarting anything, since disabling it was denied from this session. Nothing was deleted, so G5 can resume from its snapshots.
- **What I expect.** Nothing runs until Moe decides. 174–178 stay open.
## 2026-11-24, midday: upscaler done; recursion report (169–173); G5 started

- **What changed.**
  - The upscaler finished at 12:32 (`notes/upscaler/`, pipeline commit).
  - `analysis/recursion/upscaler_stripes.py` measures what the model adds. `notes/recursion_report.md` scores 169–173: 169 wrong, 170 right, 171 wrong, 172 right, 173 right.
  - **Moe's decision (2026-11-24): G5 at the same rules.**
    - Predictions 174–178 and the brief extension were written first.
    - Then `GENS = (2, 3, 4, 5)`, and the `recursion_readouts` and `final` markers were removed after `upscaler` was marked done.
    - The pipeline picked G5 up at 12:43; packages are tagged `g5-paths`.
  - Full-screen renders of upscaled G4 samples are in `runs/g4/fullscreen/`, outside git.
- **Why this approach.** G5 waited for the upscaler so the two never share the GPU. The recursion readout reruns over G1–G5 at the end.
- **What I expect.** G5 training until about Thursday 21:00, then FID, readouts and walks into Friday morning. See predictions 174–178.

## 2026-11-24, night: G4 latent walks done and reported; 172 scored; recursion readout done; upscaler running

- **What changed.**
  - The G4 walks finished at 00:09. Their readouts and the recursion readout are in, committed by the pipeline (`notes/gen4/latent/`, `notes/recursion/`).
  - `notes/gen4_latent_report.md` scores 172 (right). It adds G4 to `stripes_in_walks.csv` and computes the taste intervals.
  - The upscaler stage started at 00:19.
- **Why this approach.** The G4 walks are the last of the run, so their stripe link closes the walk-step series.
- **What I expect.** The upscaler trains 100k iterations, then evaluates on held-out cells (prediction 173). After that come the recursion report and `final`.

## 2026-11-23, evening: G4 GANs done and reported; 169–171 scored; G4 latent walks running

- **What changed.**
  - G4 training finished at 20:05 (3,840 kimg each, no restarts). FID and readouts are in `notes/gen4/gan/` (pipeline).
  - `notes/gen4_gan_report.md` scores 169 (wrong), 170 (right) and 171 (wrong, null part).
  - The cross-generation readout ran on G1–G4 (`notes/gen4/gan/cross_generation_g1_g4.csv`) and chroma_y on all sets.
  - Same-seed and far-end sheets added.
- **Why this approach.** 169–171 concern the G4 GANs, so they are scored as soon as those exist. 172 (time in the G4 walks) and 173 (upscaler) wait for their stages, then the recursion report.
- **What I expect.**
  - The G4 walks end about 00:15. The recursion readout and the upscaler follow, then `final`.
  - The null walker should again linger on stripes in G4. The curious walker should not.

## 2026-11-21, midday: G3 latent walks done and reported; G4 packages building

- **What changed.**
  - The G3 latent walks finished at 12:34; the pipeline's readouts are in `notes/gen3/latent/`.
  - `notes/gen3_latent_report.md` adds the taste intervals (`taste_ci.csv`) and `stripes_in_walks.py` for G3.
- **Why this approach.** It uses the same readouts as G2, plus the stripe link that the G3 GAN report found, so the walk step of the loop can be followed generation by generation.
- **What I expect.**
  - The G4-curious package will be about as striped as G3-curious's samples; the G4-null package about 1.5 × stripier.
  - G4 training runs until about Tuesday morning.

## 2026-11-21, morning: G3 GANs done and reported; chromatic stripes measured post hoc; G3 latent walks running

- **What changed.**
  - **G3 training** finished at 08:30 (3,840 kimg each, 55.3 h, no restarts). The G3 FID and readouts ran cleanly (`notes/gen3/gan/`, committed by the pipeline). The G3 latent walks started at 09:32.
  - **`notes/gen3_gan_report.md`:** interim readings for 169–172. 169 is already against the data; 170 is consistent; 171's null part is already outside its band.
  - **New, post hoc:**
    - `analysis/recursion/chroma_stripes.py`: chroma_y, the vertical change in each channel minus brightness;
    - `analysis/recursion/stripes_in_walks.py`: per step, tile stripes against interest and the next offer radius.
    - Outputs are in `notes/recursion/chroma_stripes.csv` and `stripes_in_walks.csv`.
  - **Figures:** the same 10 seeds across G1–G3 and the G3 far ends (`notes/gen3/gan/`).
- **Why this approach.**
  - The G3 samples are visibly dominated by coloured, slanted scan lines, while the existing row roughness fell in curious. That statistic averages brightness along pixel rows, so it cannot see them.
  - A second statistic was added next to it, labelled post hoc. The old one is unchanged, and predictions stated on it are still scored on it.
  - Splitting the loop into walk steps and GAN steps answers where the apparatus grows. The walks show a ×1.25–2.43 rise per generation, the GANs ×1.00–1.16.
- **What I expect.**
  - The G3 walks end about 12:30, then G4 packages and training (about Tuesday 2026-11-24 morning), the recursion readout and the upscaler.
  - If the walk effect belongs to the loop, the G4 package will again be stripier than G3's samples, in both conditions. The G3 walks should again link stripes to close offers.

## 2026-11-18, evening: G2 GANs done and reported; G2 latent walks running

- **What changed.**
  - **G2 training** finished at 20:54 (3,840 kimg each, no restarts). The first full-size G2 FID and readouts ran cleanly (`notes/gen2/gan/`, committed by the pipeline).
  - **`notes/gen2_gan_report.md`** scores the predictions: 164 right, 165 right, 166 wrong, 167 right, 168 right. It adds early readings for 169 and 171.
  - **`analysis/recursion/readouts.py`** ran on G1 and G2 ahead of its pipeline stage. The table is in `notes/gen2/gan/cross_generation_g1_g2.csv`; the pipeline reruns it over G1–G4.
  - **Visual sheets** of 8 seeds at ψ = 1, 2 and 3 are in `notes/gen2/gan/<cond>_far_ends_psi1-3.png`.
  - **The G2 latent walks** started at 21:57 (α_min 16.7° and 14.1°, against the real G1 15 km reference).
- **Why this approach.** Prediction 165 needed the spread across samples, so the recursion readout ran early on the two finished generations. Nothing in the pipeline changed.
- **What I expect.**
  - The G2 walks end about midnight. The G3 packages and training follow, with G3 done about Saturday evening.
  - The banding rise and the null's walk effect (findings 4–5 of the G2 report) should show again in G3 if they belong to the loop rather than to one seed.

## 2026-11-17, midday: G3 and G4 queued; the recursion readout and the Landsat 1 upscaler

- **What changed.**
  - **Moe's decisions (2026-11-17):** G3 and G4 at the same rules, then the upscaler, then stop. Recorded in `notes/brief_g2.md` (extension).
  - **`scripts/g1_lib.py`:** the generation stages are generic (`stage_gen`, `GENS = (2, 3, 4)`), with new stages `recursion_readouts` and `upscaler` before `final`. Each new generation's manifests are committed and tagged `g<g>-paths` by the pipeline.
  - **`analysis/recursion/readouts.py`:** coverage of the real G1 package, spread and colour/texture statistics per generation, plus a collapse flag. Tested on G1 (recall 0.098 and 0.178, as in the GAN report); the test output was deleted.
  - **`scripts/upscaler.py`:** Landsat 1 pairs (128 → 178 px), a residual CNN, held-out evaluation and figures. Tested end to end on 400 tiles; the full pairs were built on the CPU during G2.
  - **Predictions** 169–173 were added before any G3 package.
- **Why this approach.**
  - Every generation runs under the same rules, so trends across G1–G4 aren't confounded by budget or rule changes.
  - The collapse rule is fixed before the data, so it can't be fitted to them.
- **What I expect.**
  - G2 ends about Thursday, G3 about Saturday, G4 about Tuesday morning, and the upscaler about Tuesday afternoon; then the run stops for review.
  - Neither loop meets the collapse flag by G4 (prediction 170).

## 2026-11-16, afternoon: the G1 latent walks done and reported; G2 packages and datasets built

- **What changed.**
  - **The G1 latent walks** ran 10:22–13:24: 9,999 steps and 10,000 tiles each, with no restart. The pipeline wrote the readouts (`notes/gen1/latent/`).
  - **`notes/gen1_latent_report.md`** scores the predictions: 158 wrong, 159 half right, 160 right and undecided, 161 wrong, 162 right, 163 right.
  - **`analysis/gen1/latent_taste_ci.py`**: chosen minus offered per step, with bootstrap intervals over steps (`taste_ci.csv`).
  - **G2 packages** (render check passed, at most 2 of 255) and **datasets** (curious τ = 2.62 at ESS 0.5 N) were built by the pipeline. The manifests are in `notes/gen2/packages/`, tag `g2-paths`.
- **Why this approach.**
  - The taste gaps are small, so each needed an interval before it is called a gap at all.
  - The interval is over steps of one walk; across walks and GANs these remain hints.
- **What I expect.**
  - G2 training runs about 57 h and finishes about Thursday morning; then FID, readouts, the G2 latent walks, and a stop.
  - The curious walker's texture preference is in G2-curious's training set. If prediction 166 holds, G2-curious will be more banded than G1-curious.

## 2026-11-16, morning: the G1 GANs trained and reported; the G1 latent walks running; generation 2 queued

- **What changed.**
  - **G1 training finished at 09:21:** 3,840 kimg each, in alternating 400 kimg chunks. There was one spurious restart (2026-11-14 19:14, a reused Windows pid) and no kimg were lost.
    - FID on the kept snapshots: curious 43.0 / 25.7 / 20.6 / 17.8, null 53.0 / 40.5 / 29.9 / 23.2.
    - Final ADA p: curious 0.161, null 0.141.
  - **The GAN readouts and the GAN report** (`notes/gen1_gan_report.md`): predictions 152 partly right, 153 mostly wrong, 154 deferred, 155 wrong, 156 partly right, 157 mostly wrong.
  - **The supervisor:** a job is alive only with no exit record since its start and a process created at its start. This is the pid-reuse fix.
  - **The latent walks** (`agent/latent_walk.py`, `analysis/gen1/latent_readouts.py`, stages `latent_walks` and `latent_readouts`): the step is calibrated by colour character (Moe), and the pixel observer is logged too.
  - **Generation 2** (Moe, 2026-11-16; `notes/brief_g2.md`):
    - `scripts/g2_package.py` turns a latent walk into a G1-format package, with a render check and sha256 manifest;
    - `gen/g1_gan.py` takes `--gen` and gains `inherit_budget`; the latent walker and readouts take `--gen`;
    - new stages `g2_packages` … `g2_latent_readouts` before `final`;
    - tested on test walks, and the test outputs were deleted.
  - **Predictions** 158–163 (the latent walks, with a dated note on the observer) and 164–168 (G2), each written before its run.
  - **`notes/upscaling.md` and `scripts/upscale_faithful.py`** document the resolution chain (178 px at 60 m → 256 → 128 px at 83 m) and faithful enlargement.
- **Why this approach.**
  - G2 reuses every G1 rule and G1's measured budget, so that the generations differ only by what they were trained on.
  - The latent step keeps the real 15 km reference in every generation, so "a nearby place" means the same thing across the recursion.
- **What I expect.**
  - The G1 latent walks finish around 12:30, and G2 training starts right after them.
  - G2 finishes about Thursday 2026-11-19 morning, then the pipeline stops for review.
  - Prediction 166 is the one to watch: the curious loop drifts towards the apparatus, with more banding and more band-yellow, while the null loop holds.

## 2026-11-13, evening: generation 1 moves to the PC. The world rebuilt and checked, the walks running, the pipeline and Phase A tested

- **What changed.**
  - **Device:** the PC. Quadro RTX 5000 (16 GB), driver 596.71, CUDA 13.2, Windows 11 Pro, i9-10980XE, 128 GB RAM (`runs/g1/device.txt`).
    - The walker's `.venv` was synced to `uv.lock` (it lacked rasterio).
    - The GAN side runs in `.venv-sg` (torch 2.14 + cu130, matching nvcc 13.2 for the plugins).
  - **The world, rebuilt from git** (`runs/g1/world_check.md`):
    - The first build failed the start-list check: 4 of 500 rows differed, though all 14 `clock.json` values matched. PROJ differs between macOS and Windows in the last bit, which reorders cells with tied latitudes in `index`.
    - Moe pushed the Mac's `grid.parquet`. Rebuilt from it, `clock.json` matches on all 14 values and the start list is identical (`git diff --exit-code`: 0).
    - The cache filled under the wrong labels was emptied.
  - **Windows fixes, none in the walk logic:**
    - `agent/walk.py`: the SIGUSR1 faulthandler hook is skipped where the signal doesn't exist.
    - `data/cache_cap.py`: Windows pin paths (backslashes) are normalised, so pins match again; files open in a walker are skipped instead of crashing the cap.
  - **The walks run on CPU with 3 threads,** the Mac's setting for the dry runs and the q calibration. The CPU and CUDA runs diverged within 50 smoke steps.
  - **The pipeline:**
    - `scripts/g1_pipeline.py` (a thin loop) and `scripts/g1_lib.py` (stages, state, STATUS; hot-reloaded) cover walks → packages → freeze (`g1-paths`) → walk readouts → datasets → throughput → budget (`g1-start`) → training → FID → GAN readouts.
    - `scripts/g1_job.py` records exit codes.
    - It runs under a scheduled task (S4U, registered by Moe as admin: startup, logon, every 15 min).
    - Generation-1 walks curious w000 and Null w000 started at 16:20 and 16:21.
  - **New code:**
    - `scripts/g1_package.py`: the handoff packages, with the render check against a fresh, empty-cache store.
    - `scripts/g1_verify.py`: package verification.
    - `gen/g1_gan.py`: datasets, τ for ESS = 0.5 N, throughput, budget, resumable training, FID, readouts.
    - `gen/g1_tests.py`: the Phase A tests.
    - `analysis/gen1/readouts.py gen1`: the walk readouts, plus matched clock stretches, package era, last-50 strips and the numbers for 143–151.
  - **StyleGAN2-ADA** (NVlabs d72cc7d) with one documented diff, `scripts/stylegan2ada_g1.patch`:
    - torch-2 custom ops, the sampler base class, and `grid_sample_gradfix` as in StyleGAN3;
    - scipy 1.18's `sqrtm`;
    - the seeded weighted sampler;
    - full resume (optimisers, kimg, tick, batch index, augment p, RNG; `stats.jsonl` appended);
    - a snapshot callback.
  - **Phase A tests, all passed** (on TEST packages of 200 tiles from the running walks' first checkpoint; deleted afterwards; results in `runs/g1/phase_a/`):
    - weighted sampler, 100k draws (χ² z 0.76);
    - kill/resume: Adam's step counters and the batch index equal an uninterrupted run, and kimg and augment p continue;
    - the STOP file stops a run after a snapshot;
    - both CUDA plugins compile;
    - FID with Inception cached (~6 min per fid50k_full);
    - full-size readouts (80 s per run);
    - the supervisor's watchdog (give up after 3 attempts, restart killed or stalled jobs), disk guard and status.
  - **Found and fixed by the tests:**
    - FID crashed on scipy 1.18;
    - the resume check had to survive snapshot retention;
    - the weighted precision/recall reference had fewer distinct points than the unweighted one, which inflated precision by construction. It now draws until both hold the same number of distinct tiles.
- **Why this approach.**
  - The rule was to prove the world is the Mac's before walking. The cell order is part of the world: it decides start cells and the held-out set. So a matching `clock.json` was not enough.
  - Everything that can fail in Phase B was made to fail once here, as the GAN brief asks.
- **What I expect.**
  - Both first walks reach 1977 near step 5,000 with roughly 4,500–5,000 unique tiles. Both conditions then need w001, and possibly w002, against prediction 143 (curious two walks) and 144 (the Null one long walk).
  - The pipeline then runs unattended: about 60 h of GAN work after the walks.

## 2026-11-13, afternoon: Gate B decided. The briefs, CHARTER, configs and predictions for generation 1

- **What changed.**
  - **Moe's decisions at Gate B:**
    - q = 0.10;
    - lingering from 1977-01-01, T_end 1977-12-20, the 40,000-step guard;
    - N = 10,000, one walk per condition (a second only if the first ends short);
    - only the package is cut at N;
    - nothing is cut from the data, the lost green band included;
    - the era confound is a stated limitation;
    - the quirk observer on GAN samples is deferred.
  - **`notes/brief_landsat_v2_run.md`:**
    - §§2–4 carry the thinned time offer, lingering, the guard and the end reasons;
    - §7 the one-walk rule and the era readout;
    - the handoff:
      - N, cutting the package rather than the walk;
      - 128 px described as the grid eye's resolution, not "as the walker saw it";
      - `I` named, and the Null's interest kept;
      - the render check done on the Mac;
      - checksums only in git;
      - the era confound.
  - **`notes/brief_gan_g1.md`:**
    - the same decisions;
    - the start tile's weight, and a fallback if ESS = 0.5 N can't be reached;
    - diversity against weighted and unweighted references;
    - quirk readout 2 deferred (samples saved);
    - the era confound as a limitation.
  - **CHARTER:** horizon (thinning), the ending (lingering, guard, walk length partly a setting), the Null, the premises, milestone 3 (two GANs).
  - **Configs** `configs/gen1/{curious,null}.yaml`:
    - `time_offer_p: 0.10`, `linger_from: "1977-01-01"`, `steps: 40000`;
    - `linger_from` is quoted: a YAML date would have crashed the walk's first `meta.json` write (`json.dumps` without `default=str`).
  - **`notes/gen1/time_offer_rule.md`:** q finalised at 0.10.
  - **`notes/06_characters/expectations.md`:** predictions 132–139 superseded; 143–151 (walks) and 152–157 (GANs) written.
  - **Not run:** no walk under the new configs (Moe: the work moves to the PC).
- **Why this approach.**
  - q now targets the walk's end (8,000–15,000 tiles), so lingering is counted in: about 1.22 × 906 / q ≈ 11,000 at q = 0.10.
  - Cutting the package rather than the walk keeps every walk whole for the RQ2 report.
  - Weighted and unweighted references keep the diversity comparison from favouring the Null by construction.
- **What I expect.**
  - Curious needs two walks to reach 10,000 tiles; the Null needs one, which runs to the guard (143–144).
  - The Null's package ends before mid-1974 while the curious package reaches 1977 (145). The era confound will be the largest single difference between the two GANs' training sets.

## 2026-11-13: brief v2 to Gate B. The clock world, the dry runs, and the long phase

- **What changed.**
  - **Built (Gate A, tag `gen1-gateA`):**
    - **The clock world** (`data/landsat1_world.py clock`): every cell's acquisitions, one product per date (the highest level, ties by product ID); 31.8 M acquisitions; start pool 250,218 cells; a seeded start list of 500 (`startlist`).
    - **The clock** (`agent/clock.py`; `stack: clock` in `agent/walk.py`):
      - offers are shown at the acquisition closest to the clock;
      - the time offer is the next pass at the current cell;
      - the end rule is the clock reaching T_end, or the step cap.
    - **Walks** run as `--walk K --phase P`. Checkpoints with resume every 1,000 steps (bit-identical, tested), contact sheets every 500 steps, `walk.json`. There is no death path.
    - **The cache cap** (`data/cache_cap.py`): LRU by mtime; tiles visited by running walks are pinned (Moe: cap + LRU).
    - **Tests:** 26 in `tests/test_clock.py`.
  - **Dry runs (Gate B):** curious and Null on start cells 0–2. Report: `notes/dryrun_report.md`; tables and figures in `notes/gen1/dryrun/`. Predictions 122–131 scored.
  - **Fixed on the way:**
    - fresh and cached tiles rendered differently (float32 against float16; e12 walks too);
    - a lock deadlock in the store;
    - three walkers swapping on the Mac (now two side by side, smaller in-RAM caches);
    - GDAL_CACHEMAX passed as a string, which failed every read for 40 minutes (my bug);
    - the MTL's NULL calibration of band 4, which made every scene from April 1977 on fail. The band is now read as missing.
  - **Rerun:** three dry runs that had lost offers to that last bug; the old runs are in `runs/dryrun_prefix/`.
  - **CHARTER:** the spec file was renamed to `notes/brief_landsat_v2_run.md` to match the CHARTER, and GAN training in milestone 3 is marked TBD (Moe).
  - **The long phase (Moe, 2026-11-13):** curious walks on start cells 3, 4, … Each walk ends when its clock enters 1977 (`--t-end`) or at 20,000 tiles (new optional end reason `tiles`, off by default). Walks continue until 20,000 pooled tiles (`scripts/gen1.sh start long`, `scripts/pool_tiles.py`). Predictions 140–142.
- **Why this approach.**
  - The brief: the architecture is frozen, and time is the only new mechanism.
  - Every fix was made at the cause, with a test where one could be written.
  - Walks that met a bug were rerun rather than patched.
- **What I expect.**
  - Gate B needs Moe's decisions: T_end (no curious dry run reached 1977-12-20), the step cap, N, and how to show the lost green band (`notes/dryrun_report.md`, "For review").
  - The long phase takes about 6–12 h on the Mac.
  - The two hints to test with more start cells: the curious walker lives far from its clock, and it waits to learn rather than to see something new.

## 2026-11-12, evening: the mission factorial read

- **What changed.**
  - **The 18 mission walks are read.** Report: `notes/12_two_eye/observations.md`. Tables: `notes/12_two_eye/results/l1/`. Viewers for the two-eye walks. Contact sheet: `results/e12_l1_two_top4_s0_contact_p1.png`. Predictions 96–121 scored.
  - **Bugs fixed after the walks:**
    - the readout `max_km_from_start` used a flat-degree distance (now great-circle);
    - the contact sheet and the viewer showed each cell's earliest image instead of the acquisition the step showed.
  - **STATE.md** rewritten, keeping Moe's new RQ wording.
- **Why this approach.** The brief's readouts, computed per image (cell and acquisition), against the two-eye Null. With two seeds, only hints.
- **What I expect.**
  - The findings to check with more seeds: the shared taste for clear, dark tiles (the apparent taste for earlier acquisitions was mostly place memory, corrected after review); stripes drawing the detail-eye; the flight from the red night field; the early time well as an escape from the night start; the two-eye walker as a homebody.
  - Before longer walks the cache needs a size cap: 18 walks filled 16 GB.

## 2026-11-12: the factorial moves to the whole Landsat 1 mission, with revisits through time

- **What changed.**
  - **The pass factorial stopped** after 6 of 18 walks (`e12_v1`, `_null`, `_grid_mean`, `_grid_top4`, `_grid_top1`, `_two_top4`, seed 0). The three walks running at the stop (`e12_two_top4_g2_s0`, `_shifted_s0`, `_shuffled_s0`) were aborted, and their run folders and logs deleted.
  - **The revisit rule** (`stack: revisit_next` in `agent/walk.py`; `data/landsat1_world.py stack`; image keys in `data/landsat1_store.py`):
    - Each cell keeps its acquisitions in date order, one per day: 31.8 M in all, a median of 7 per cell, up to 169. Overlapping scenes of one pass are the same scan lines, so the nearest scene centre stands for the day.
    - The first visit shows the earliest acquisition, each revisit the next one. A cell whose stack has run out is no longer offered.
    - Memories are kept per image, so a revisit never overwrites the memory of an earlier date.
    - The default, `earliest_only`, is every earlier walk. Checked bit-identical: v1 for 60 steps; two eyes for 60 steps against `e12_two_top4_s0`.
  - **The start** is where the archive begins: the cell nearest the centre of `LM01_L1GS_136214_19720725`, the first Landsat 1 scene in Collection 2 (25 Jul 1972, 04:00 UTC, a night pass, sun −15°). That is cell `479U_839L`, South Dakota. The publicised "first light" image (Dallas–Fort Worth, the same day, 16:31 UTC) is the sixth scene of the first daylight pass.
  - **New configs** `configs/12_two_eye/e12_l1_*.yaml`: the same nine conditions on `world: landsat1`. Predictions 111–121 were written before any of their walks. Batch: `scripts/hikes_e12.sh start l1`.
  - **Viewer and films.** `analysis/e12/walk_viewer.py` is the e09 viewer plus a two-eye card. `analysis/e10/film_pass.py --tile-only` renders only the tile, centred on black (`runs/e10_films/e12_two_top4_s0_tile.mp4`).
  - **Reproducibility.** `meta.json` now records `torch_threads`. Walks agree bit for bit only at the same thread count: three threads against the default diverge at 1e-8 by step 10, though the tiles chosen were the same over 60 steps.
  - **Not built**, per Moe: the full-tile rule (dropping tiles whose fill touches the border).
- **Why this approach.**
  - Moe: the wanderers walk the whole mission. "Earliest per cell" was meant as the first visit of a stack, not a single image per cell.
  - The single pass is a strip 177 km wide. Every step longer than ~90 km can only go along the track, and its offers snap onto the strip's edge.
  - On that edge, the glance chased the black wedges of partial cells: 59 % of `e12_two_top4_s0`'s chosen tiles, against 21 % in the Null.
- **What I expect.**
  - A **time well**: with novelty in the drive, a revisit brings a new image, so returns pay. In a 100-step smoke walk, 61 steps were revisits within ~30 km of the start.
  - Whether the drive still sends walkers far is open (prediction 113).
  - The mission factorial takes roughly 3–4 h, fetching included.

## 2026-11-12: the Landsat 1 world and walker v2's two eyes (brief `notes/brief_landsat_pipeline.md`)

- **What changed.**
  - **The world** (`data/landsat1_world.py`): the Major TOM grid (checked against the archive: centres identical), its land mask, a candidate table of every Landsat 1 acquisition covering each cell (34 M pairs), and the earliest rule. 1,466,863 cells.
  - **The lazy store** (`data/landsat1_store.py`):
    - COG windows from Planetary Computer, TOA from the MTL; night scenes without the sun term.
    - e10's sqrt tone and one global stretch from 2,000 random cells.
    - Quirk shares per cell and per 4 × 4 crop.
  - **Portrait**: `notes/11_landsat1_mission/world.md`.
  - **Walker v2** (`agent/eyes.py`, `eye: grid | two_eye`):
    - a glance at the whole tile and a grid of 16 crops, each with its own network and memory;
    - top-k pooling, the checkerboard progress probe;
    - a v1 shadow, and full logging (decomposition, crops, glance error maps, forgetting set).
    - v1 is bit-identical.
  - **The test bed**: e10's pass, rebuilt at 256 px in sqrt tone (the existing 256 px world was linear), with its quirk tables.
  - **Predictions 96–110** were written before the pass factorial.
  - **Found on the way:**
    - Planetary Computer's `proj:epsg` drops the zero of UTM zones 1–9 on 27,171 Landsat 1 items.
    - The research figures of 2026-11-11 used the linear stretch on a sqrt tone.
- **Why this approach.** The brief. Every option defaults to v1, and every hand-set choice is a named config key (log: `notes/12_two_eye/log.md`).
- **What I expect.** The two eyes separate "an interesting tile" (the glance) from "a tile containing something interesting" (the grid). The logs allow each choice to be split between them.
