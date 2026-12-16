# Experiment 19: the wanderer in an embedding world — report (2026-12-16)

Decision: Moe, 2026-12-15 (an embedding compass on Landsat 1 itself, no time; about 300k random tiles; the radius rule; 1,000 steps, one seed per condition first). Brief: `notes/brief_embedding_navigation.md`. Predictions 221–226: `notes/06_characters/expectations.md`, stated before the map was built (`6bb67c4`). Code: `data/landsat1_embed.py`, `agent/embed_walk.py`, `configs/19_embed/`, `scripts/e19_run.sh`. Readout: `analysis/e19_embed/readout.py`; post hoc: `analysis/e19_embed/posthoc.py`; sheets: `analysis/e19_embed/sheets.py`. Tables: `results/walks.csv`, `taste.csv`, `runs.csv`, `pool.json`, `posthoc.json`.

**The world.** 299,997 of 300,001 pool tiles were mapped; 4 could not be fetched.
- The map is the glance autoencoder: 20 epochs on CPU, validation MSE 0.0063 → 0.0016, no overfitting.
- α_min = 22.7° (the median angle of a real 15 km step in the same scene) and α_max = 62.9° (a real 2,000 km step within 9 days).
- In this map the two real distances overlap widely: 15 km steps span 2.5–80° (5th to 95th percentile), 2,000 km steps 11–143°, and random pairs have a median of 82°.

**The walks.** Curious and Null, seed 0, 1,000 steps each, born on 479U_839L at 1972-07-25.
- There is no clock: the tile dates run from 1972-07-26 to 1977-11-08 (curious) and to 1977-11-27 (Null), in no order.
- Readouts cover steps 51–999 unless named.
- **One seed per condition: every comparison below is weaker than a hint.**

Sheets (by eye; git-ignored with the runs):
- `runs/landsat1/e19_curious_s0/taken.jpg`
- `runs/landsat1/e19_null_s0/taken.jpg`
- `runs/landsat1/e19_pool_random.jpg`

## Short version

- **The map has two halves, and both walks stay in the dark one.**
  - The pool is half bright: cloud, snow, ice and the yellow 1977 band. Both walks are dark red, grey and blue land and water.
  - Tiles taken: mean glance brightness 81 (curious) and 87 (Null) against the pool's 134. More than half cloud: 0.011 and 0.042 of tiles against 0.35. Dated from April 1977: 0.005 and 0.02 against 0.06.
  - The cause is the map's shape (post hoc). Cloudy and clear tiles sit 140° apart, centroid to centroid. From a clear tile, only 5 % of the α_min shell is cloudy, and 6 % of the α_max shell.
  - The offer shell never reaches beyond 79° (α_max × 1.25), so a walk among clear tiles is rarely offered anything else. The Null shares this, so it is the map's and the shell rule's doing, not the eye's.
- **Boredom is the only way across, and both walks come back.**
  - Bright tiles are taken only in the stretches where the drive had pushed the angle to α_max: curious steps 71–132; Null steps 555–660 and 776–866. Those stretches have mean cloud 0.20–0.27; the rest of each walk has 0.002–0.004.
  - At α_max, a cloudy tile's shell is 69 % non-cloudy, so the walk drifts back.
- **The curious walker settles; the Null keeps getting bored.**
  - After its one early excursion, the curious walk stays at α_min on 86 % of steps, in runs of median 18 steps (longest 329). The Null: 65 %, median 6 (longest 186).
  - The radius rule makes places in the map as on the planet.
- **Geography dissolves.**
  - A step covers a median of 4,600–4,700 km on the ground, even at α_min. Steps within 100 km: 0.1 % (curious) and 0 % (Null).
  - Offers are a median of 4,960–5,150 km from the current tile, against 5,280 km for random pool pairs: the map's neighbours are barely nearer than chance.
- **The curious walker's interest is the glance's.** At its choice the glance holds 0.63 of interest and progress 0.04, against 0.38 / 0.26 on the planet (generation 1). The Null's random choices show 0.37 / 0.23.
- **No taste for clear over cloud, because nothing cloudy is offered.** Chosen minus offered cloud is +0.003 in both walks; the curious walker's offers average 0.014 cloud.
- **Predictions:**
  - 221: right;
  - 222: wrong;
  - 223: wrong, the opposite sign;
  - 224: wrong, the opposite sign;
  - 225: right;
  - 226: right.

## Tables

### Per walk (steps 51–999 unless named)

| | curious | Null | pool / random |
|---|---|---|---|
| unique tiles (all steps) | 987 | 992 | |
| revisits (all steps) | 0.013 | 0.008 | |
| km per step, median | 4,678 | 4,591 | 5,279 (random pairs) |
| km per step at α_min, median | 4,593 | 4,224 | |
| steps within 100 km | 0.001 | 0.000 | 0.0007 (random pairs) |
| km to offers, median | 4,961 | 5,148 | 5,279 |
| 30° boxes reached (all steps) | 41 | 40 | |
| steps at α_min | **0.87** | 0.65 | |
| steps in runs ≥ 5 at α_min | 0.85 | 0.62 | |
| runs at α_min: count / ≥ 5 / median / mean / longest | 17 / 11 / **18** / 48 / 329 | 28 / 15 / 6 / 22 / 186 | |
| α 75th percentile | 22.7° (= α_min) | 29.5° | |
| shell short of 8 offers | 0.005 | 0.001 | |
| shell size, median | 45,243 | 43,172 | |
| angle per step, median | 25.2° | 24.9° | |
| date gap per step, median (days) | 463 | 495 | 496 (random pairs) |
| night share (all steps) | 0.010 | 0.010 | 0.007 |
| quirky share (all steps) | **0.12** | **0.17** | 0.49 |
| glance brightness (all steps) | 81 | 87 | 134 |
| dated from 1977-04-01 (all steps) | 0.005 | 0.020 | 0.061 |
| best offer taken | 0.64 | 0.12 | 0.125 (chance) |

Quirky (prediction 223) means fill > 0.5, cloud > 0.5, night, or stripe > 0.05 in a seen band. In the pool: cloud > 0.5 is 0.35, stripe > 0.05 is 0.27, fill > 0.5 is 0.003, and night is 0.007.

### The eye's taste (chosen minus mean offered, steps 51–999)

| | curious | Null |
|---|---|---|
| cloud: chosen / offered / difference | 0.017 / 0.014 / +0.003 | 0.051 / 0.047 / +0.003 |
| fill | 0.002 / 0.006 / **−0.004** | 0.007 / 0.008 / −0.001 |
| stripe (max of seen bands) | 0.018 / 0.019 / −0.001 | 0.025 / 0.025 / 0.000 |
| night | 0.008 / 0.010 / −0.001 | 0.009 / 0.011 / −0.002 |

### Interest at the choice (mean shares, steps 51–999)

| | glance | grid | progress |
|---|---|---|---|
| curious, all | **0.63** | 0.33 | **0.04** |
| curious, at α_min (812 steps) | 0.64 | 0.33 | 0.02 |
| curious, above α_min (128 steps) | 0.53 | 0.33 | 0.15 |
| Null, all | 0.37 | 0.40 | 0.23 |
| Null, at α_min | 0.39 | 0.38 | 0.23 |
| Null, top quarter of α (238 steps) | 0.35 | 0.43 | 0.23 |
| planet, generation 1 curious (`notes/gen1_report.md`) | 0.38 | 0.35 | 0.26 |

For the curious walk the "top quarter of α" is the steps above α_min: its 75th percentile is α_min itself.

### The map's two halves (post hoc, `results/posthoc.json`)

| | cloudy share of the shell at α_min | at α_max |
|---|---|---|
| seen from clear pool tiles (cloud < 0.05) | 0.05 | 0.06 |
| seen from cloudy pool tiles (cloud > 0.5) | 0.81 | 0.31 |
| seen from the curious walk's tiles | 0.0003 | |
| seen from the Null walk's tiles | 0.03 | |

- Angle between the centroids of cloudy and clear pool tiles: 140°.
- Median shell size at α_min by cloud:
  - < 0.05 cloud: 33,600;
  - 0.05–0.25: 0;
  - 0.25–0.5: 0;
  - 0.5–0.75: 2,400;
  - > 0.75: 41,200.
- Partly cloudy tiles have no neighbours at 17–28° and are reached at α_min only by top-up. Very cloudy tiles have the largest shells, so a uniform walk on the shell would visit them *more*. The avoidance is a matter of reach, not of neighbour count.

### Stretches above α_min (8+ steps)

| walk | steps | largest α | mean cloud taken |
|---|---|---|---|
| curious | 71–132 | 62.9° | **0.21** |
| curious | 186–195, 226–233, 237–244 | 32–38° | 0.01 |
| Null | 103–122, 131–140, 521–553, 719–731 | 30–54° | 0.00–0.01 |
| Null | 555–660 | 62.9° | **0.20** |
| Null | 776–866 | 62.9° | **0.27** |
| Null | 979–997 | 62.9° | 0.03 |

Cloud taken at α_min: curious 0.004, Null 0.002.

## Findings

1. **The map divides the archive into a dark half and a bright half, and the walks live in the dark one.**
   - Clear land and water sit 140° from cloud, snow and the 1977 band.
   - The offer shell (α ± 25 %, at most 79°) seldom spans the gap. Both walkers took quirky tiles at 0.25 × and 0.35 × the pool's share, and bright tiles almost never.
   - Set by hand: the glance as the map's view, the shell rule, α_max from a real 2,000 km step. Emerged: the map's split and the walks' confinement to one half. The Null shares it, so it says nothing about the eye.
   - *RQ2 (how much of the attention follows the apparatus); chapters 6 and 7.*
2. **Boredom is the bridge.**
   - The walks reach the bright half only when the drive has pushed the angle to α_max, and they come back once interest returns.
   - In this map the radius rule decides which half of the archive a walk sees.
   - The curious walker crossed once, early (steps 71–132). The Null crossed twice, late (555–660, 776–866).
   - *RQ2 (movement readouts); chapter 7.*
3. **The curious walker settles in the map.**
   - It stays at α_min on 86 % of steps in long runs (median 18, longest 329). The Null: 65 %, median 6.
   - It takes the best offer on 64 % of steps, against 12 % (chance) for the Null.
   - On the planet, curious places were short bursts (e14, e18). In the map, near offers are look-alikes, and novelty seems to stay high enough among them to hold the drive. One seed.
   - *RQ2; chapters 7 and 8.*
4. **The glance carries the curious walker's interest; progress almost vanishes.** Glance 0.63 and progress 0.04, against 0.38 and 0.26 on the planet.
   - The offers are drawn by the glance's own kind of distance. Since every offer is at the same map angle, the eye's glance novelty may still separate offers sharply.
   - Why progress falls to 0.02 at α_min is open.
   - The Null's shares (0.37 / 0.40 / 0.23) are close to the planet's, so this is the curious walker's.
   - *RQ2 (interest decomposition); chapter 7.*
5. **Geography dissolves; dates scatter.**
   - Steps cover 4,600 km and offers 5,000 km, against 5,280 km for random pairs. A step joins a tile of one year to a tile of another (median gap 463–495 days, random 496).
   - The map's neighbours are nearly as scattered over planet and mission as chance.
   - *RQ1 (what the world offers at each step); chapters 2 and 5.*
6. **No taste is visible where nothing is on offer.**
   - Chosen minus offered cloud is +0.003 in both walks. The clear-over-cloud lead of e17 cannot show when offers average 0.014 cloud.
   - Fill: −0.004 in the curious walk against −0.001 in the Null, too small to read with one seed.
   - *RQ2 (offer → choice against the Null); chapter 7.*
7. **By eye.**
   - The curious walk's first five tiles are a dark striped red, flat yellow, black, yellow and black: fill and the 1977 band, from its night birthplace. This echoes e17's "newborn eye opens on void and glitch"; the Null's first tiles are ordinary.
   - Later the curious walk drifts towards water: lakes, coasts and dark-blue sea grow over its last 500 steps.
   - The Null stays on red-brown land, with more visible stripes.
   - Both excursions into the bright half read as a band of white, pale yellow and grey across the sheet.
   - *RQ2; chapters 7 and 9 (film).*

## Against the predictions

- **221 right.** The median km per step exceeds 1,000 in both walks (4,678 and 4,591), and steps within 100 km are 0.1 % and 0 %, at α_min too.
- **222 wrong.** Chosen minus offered cloud is +0.003 for the curious walk (stated: negative) and +0.003 for the Null (within ±0.01: right). Why wrong: the walks stay in the clear half, where there is no cloud to avoid. The reason given (the eye scores what it is shown) was not tested, because what it is shown holds no cloud.
- **223 wrong, the opposite sign.** Quirky tiles taken are 0.12 (curious) and 0.17 (Null), against the pool's 0.49; the Null's share needed to be at least 0.74. The basins exist, but the walks stay *outside* the apparatus' basin, not in it. Why wrong: the walk starts in the clear half (after its first few steps) and the shell does not reach the other.
- **224 wrong, the opposite sign.** The glance's share is higher at α_min (0.64) than above it (0.53). Its reason, that near offers are glance look-alikes, does not hold for the walker's own glance eye: the map is frozen and the eye is grown from random weights. Caveat: the curious walk has no top quarter of α distinct from α_min, so "above α_min" (128 steps) stands in for it.
- **225 right.** At α_min in runs of 5+: 0.85 (curious) and 0.62 (Null), both above a third. The curious walk's runs are longer (median 18 against 6; mean 48 against 22).
- **226 right.** The median date gap is 463 and 495 days (> 365). The Null takes night tiles at 1.45 × the pool's share (≤ 3 ×).

## For review

- **Whether the split is wanted.**
  - The confinement comes from the map (a glance autoencoder) meeting the shell rule. Brightness dominates a 32 px glance at 64 dimensions, so cloud and snow form their own half.
  - A map that is not the glance's (the grid, a foundation model) would be a different world. A shell rule that reaches further (α_max from a random pair, about 82°) would let boredom cross more often.
  - Both are premises: changing them after seeing the walks is a new stated test.
- **Where the walk starts decides the half.**
  - The night start tile and its first steps fall into the dark half, and the walk stays.
  - A seed started in the bright half could show the opposite, but the archive's first scene is the premise, and every walk is born there.
- **The next step, if the world is kept:** seeds 1–3 per condition (four seeds for a lead), for findings 2–4. Then the brief's "not in this round": longer walks, other maps, a 2-D display for the film.
