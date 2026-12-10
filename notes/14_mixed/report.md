# Experiments 14 and 15: giving curiosity the shape of the walk — report (2026-12-09)

Decision: Moe, 2026-12-09 ("set up both, mixed-distance first"). Predictions 186–194: `notes/06_characters/expectations.md`, committed before any walk (`86a4cf2`). Code: `agent/walk.py` (`radius_mode: mixed`, `drive_signal: novelty_abs`), `agent/compass.py`, `agent/eyes.py`; batch `scripts/hikes_e14.sh`, tag `e14-e15-start` (`91e75a5`). Readout: `analysis/e14_mixed/readout.py`; brightness refill `analysis/e14_mixed/fill_images.py`. Tables: `results/` (`walks.csv`, `gaps.csv`, `mixed_slots.csv`, `mixed_slot_novelty.csv`).

Walks: the e12 mission world (`stack: revisit_next`, born in the archive's first scene, South Dakota, 1972-07-25), 1,000 steps, two eyes top-4, seeds 0–3 per condition; 24 walks:
- the current design, `e12_l1_two_top4` and `e12_l1_null` (seeds 0–1 from e12, 2–3 new in this batch);
- e14, `e14_l1_two_top4_mixed` and `e14_l1_null_mixed`;
- e15, `e15_l1_two_top4_abs` and `e15_l1_null_abs`.

This world predates the v2 clock: there is no time offer and no wanderer clock. The date given for each walk is the acquisition date of its last tile. Every walk starts on 1972-07-25. Curious walks end between 1972-07-26 and 1974-01-21; Null walks end between 1972-07-25 and 1974-01-22. All walks of a design cover the same 1,000 steps.

Readouts start at step 50, and the drive is read from step 100.

## Short version

- **Mixed distances (e14) give the curious walker a shape the Null does not have.**
  - Each step offers one tile at each of eight distances, from 15 to 2,000 km.
  - The curious walker takes one of the two nearest on 38–44 % of steps. The Null takes them on 25–26 %, about what chance gives (2 of 8).
  - The gap appears in all four seeds.
- **The reason is the walker, not the radii:**
  - For the curious walker, near offers are more novel than far ones. Novelty falls steadily with distance, from +0.50 SD at 15 km to −0.44 SD at 2,000 km (z within the step).
  - For the Null the gradient is flat (−0.04 to +0.06).
  - Having chosen novel ground, the curious walker stands where the neighbourhood is more novel than the world at large.
- **The radius rule's logic emerges from the choice (post hoc).** Under mixed offers no rule ties distance to the drive. Yet the more interesting the curious walker's current tile, the nearer its next step: ρ −0.10 to −0.24 in four of four seeds, against −0.01 to +0.05 for the Null.
- **Places do come back, but as short bursts.**
  - Curious walks have 6–12 places (runs of at least five near steps), against 0–2 for the Null.
  - The places last 5–7 steps, not the 40–140 of the current design.
  - They are only a little above what the curious walker's near share would give by chance (4–9 per walk under shuffling).
  - Novelty does not hold the walker in place for long. It returns it to near ground often.
- **The tastes survive and grow stronger.**
  - Under mixed offers the curious walker avoids cloud and brightness more than under the current design: cloud −0.08 to −0.11 against −0.04 to −0.07; brightness selz −0.27 to −0.52 against −0.22 to −0.36.
  - The Null shows no gap.
- **The absolute yardstick (e15) collapses.**
  - Measured against 200 held-out tiles of the whole world, the ground the walker stands on is always more novel than the world's median: 1.4–1.7 × for curious, 1.1–1.4 × for the Null.
  - Even the offers it does not take are above the yardstick.
  - So the drive almost never falls below zero, and the curious walker stays at 15 km on 99–100 % of its steps.
  - The predicted separation from the Null holds (191, 192), but only because the curious walker never leaves r_min.
- **The current design with four seeds:**
  - In share of steps at r_min, curious minus Null has no consistent sign (3 of 4 positive), as predicted.
  - In places it does: the curious walker has fewer places in four of four seed pairs, and (post hoc) longer ones in four of four. The prediction of no consistent sign was wrong here.
- **Predictions:**
  - 186: wrong for curious (1 of 4 seeds above 40 %), right for the Null;
  - 187: partly right (more places, not longer ones);
  - 188: right by the letter, too thin to count;
  - 189: right; 190: wrong; 191: right; 192: right; 193: wrong;
  - 194: partly right (wrong on current-design places).

## Tables

### Per walk (steps from 50)

| design | walker | near (≤ 30 km) s0–s3 | at r_min s0–s3 | places s0–s3 | median place (steps) | unique cells | reach (km, max from start) |
|---|---|---|---|---|---|---|---|
| current | curious | 0.87 / 0.97 / 0.96 / 0.87 | 0.83 / 0.96 / 0.92 / 0.85 | 10 / 4 / 6 / 13 | 41 / 126 / 137 / 69 | 709 / 603 / 584 / 744 | 4,661 / 2,532 / 3,829 / 13,106 |
| current | Null | 0.92 / 0.67 / 0.91 / 0.85 | 0.87 / 0.65 / 0.87 / 0.80 | 12 / 8 / 8 / 15 | 35 / 52.5 / 67.5 / 28 | 661 / 729 / 635 / 711 | 5,126 / 16,434 / 15,129 / 10,797 |
| mixed (e14) | curious | 0.44 / 0.38 / 0.39 / 0.38 | 0.25 / 0.20 / 0.23 / 0.21 | 12 / 11 / 6 / 8 | 6.5 / 6 / 7 / 5.5 | 953 / 957 / 952 / 962 | 15,822 / 17,083 / 16,888 / 6,355 |
| mixed (e14) | Null | 0.26 / 0.26 / 0.26 / 0.25 | 0.14 / 0.11 / 0.13 / 0.13 | 0 / 1 / 2 / 1 | – / 6 / 6 / 5 | 980 / 983 / 980 / 980 | 15,077 / 9,173 / 14,103 / 14,253 |
| absolute (e15) | curious | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.99 / 1.00 | 1 / 1 / 2 / 1 | 946 / 947 / 473 / 950 | 481 / 609 / 605 / 548 | 1,878 / 801 / 2,591 / 721 |
| absolute (e15) | Null | 0.98 / 0.93 / 0.92 / 0.88 | 0.98 / 0.79 / 0.82 / 0.71 | 1 / 5 / 6 / 8 | 931 / 251 / 116 / 43 | 427 / 676 / 642 / 658 | 2,322 / 10,486 / 5,717 / 726 |

### Mixed distances (e14): how novel each distance's offer is, and how often it is taken (mean over 4 seeds, range in brackets)

| distance | curious: novelty z | curious: taken | Null: novelty z | Null: taken |
|---|---|---|---|---|
| 15 km | **+0.50** (0.47 to 0.57) | 0.25 | −0.04 | 0.13 |
| 30 km | +0.35 (0.29 to 0.41) | 0.20 | −0.02 | 0.15 |
| 61 km | +0.22 | 0.17 | −0.05 | 0.15 |
| 122 km | +0.01 | 0.14 | 0.00 | 0.13 |
| 246 km | −0.12 | 0.12 | −0.01 | 0.15 |
| 494 km | −0.26 | 0.10 | +0.01 | 0.15 |
| 994 km | −0.35 | 0.10 | +0.06 | 0.14 |
| 2,000 km | **−0.44** (−0.51 to −0.35) | 0.10 | +0.05 | 0.14 |

The novelty is pooled grid and glance novelty, z within the step's offers. "Taken" is the share of offers at that distance that were chosen. The Null's shares are not exactly 1/8 because some offers are missing where the archive has no cell.

### Rhythm: places against chance, and the drive against the next distance (post hoc)

| design | walker | places s0–s3 | places if near steps were shuffled | P(near after near) | ρ(drive now, log distance next) |
|---|---|---|---|---|---|
| current | curious | 10 / 4 / 6 / 13 | 62 / 22 / 34 / 62 | 0.98–1.00 | −0.02 to −0.28 |
| current | Null | 12 / 8 / 8 / 15 | 52 / 43 / 54 / 64 | 0.97–0.99 | −0.19 to −0.34 |
| mixed | curious | 12 / 11 / 6 / 8 | 8.9 / 4.7 / 5.2 / 4.3 | 0.43–0.48 (near share 0.38–0.44) | **−0.10 to −0.24** |
| mixed | Null | 0 / 1 / 2 / 1 | 0.7 / 0.8 / 0.8 / 0.6 | 0.23–0.28 (near share 0.25–0.26) | −0.01 to +0.05 |

Under the current design the radius rule ties distance to the drive by hand, so the curious and Null walkers both show the negative ρ. Under mixed offers nothing does.

### Tastes at the choice (steps from 50; cloud: chosen − offered, mean of the 16 crops' cloud; brightness: selz)

| design | walker | cloud s0–s3 | brightness s0–s3 |
|---|---|---|---|
| current | curious | −0.065 / −0.042 / −0.043 / −0.045 | −0.30 / −0.22 / −0.22 / −0.36 |
| current | Null | +0.002 / −0.007 / +0.011 / +0.003 | +0.04 / −0.03 / +0.04 / +0.01 |
| mixed | curious | **−0.112 / −0.098 / −0.082 / −0.100** | **−0.52 / −0.45 / −0.27 / −0.48** |
| mixed | Null | −0.011 / +0.001 / +0.001 / +0.015 | −0.02 / +0.03 / −0.00 / +0.01 |
| absolute | curious | −0.006 / −0.040 / −0.036 / −0.065 | −0.17 / −0.26 / −0.15 / −0.35 |
| absolute | Null | −0.006 / +0.004 / +0.006 / +0.001 | −0.05 / +0.01 / −0.01 / −0.04 |

### The absolute yardstick (e15): where the walker stands against the world (steps from 100)

| walker | drive d, median s0–s3 | share of steps with d < 0 | offered novelty / yardstick (grid, median) |
|---|---|---|---|
| curious | +0.37 / +0.51 / +0.48 / +0.56 | 0.00–0.01 | 1.34 / 1.46 / 1.43 / 1.48 |
| Null | +0.31 / +0.13 / +0.23 / +0.10 | 0.00–0.31 | 1.46 / 1.09 / 1.30 / 1.15 |

The yardstick is the median raw novelty of 200 held-out tiles from the whole world, refreshed every 25 steps. r_min applies at d ≥ 0 and r_max at d ≤ −ln 2.

### Curious minus Null, per seed pair (`gaps.csv`)

| design | at r_min s0–s3 | places s0–s3 |
|---|---|---|
| current | −0.04 / +0.31 / +0.05 / +0.05 | −2 / −4 / −2 / −2 |
| mixed | +0.12 / +0.10 / +0.11 / +0.08 | **+12 / +10 / +4 / +7** |
| absolute | **+0.02 / +0.21 / +0.17 / +0.29** | 0 / −4 / −4 / −7 |

## Findings

1. **Given the choice of distance, the curious walker stays nearer than chance, and the Null does not.**
   - It takes the two nearest distances on 38–44 % of steps, against 25–26 % for the Null, in four of four seed pairs.
   - It also stands at 15 km about twice as often as the Null (0.20–0.25 against 0.11–0.14).
   - Four seeds and a consistent sign make this a lead. It fell short of the stated 40 % in three seeds.
   - **Set by hand:** the eight distances and their spacing, the temperature (0.5), the eyes. **Emerged:** which distances it takes.
   - *RQ2, chapters 7–8 (offer → choice against the Null; movement readouts).*
2. **Near ground is more novel because the walker chose to stand there.**
   - For the curious walker, offer novelty falls steadily with distance: +0.50 SD at 15 km, −0.44 SD at 2,000 km, in all four seeds.
   - The Null's offers show no gradient.
   - The same eyes and the same world give both walkers their offers. The difference is where each stands: the curious walker has chosen novel tiles, and novelty is clustered on the ground.
   - The gradient does not weaken over the 1,000 steps. Near-minus-far novelty by quarter of the walk is +0.57 to +1.21, with no downward trend.
   - So the walker does not tire of its surroundings within this horizon.
   - **Terrain or scene? (post hoc, 2026-12-10).** About 80 % of near offers come from the same acquisition scene as the tile the walker stands on: same date, same stripes, same light. Split by scene (curious, seeds 0–3), near offers have:
     - +0.45 to +0.56 SD from the same scene;
     - +0.15 to +0.24 from another scene;
     - against −0.30 to −0.41 for far offers.
     So about two thirds of the near-over-far gap survives a change of scene, which points to the ground. The remaining third comes with the scene: the instrument's conditions of the moment. The Null shows no gap in any split.
   - **Emerged:** the gradient.
   - *RQ2, chapter 8 (how much attention follows the terrain, how much the artefacts of the instrument); RQ1, chapter 5 (what the world offers at each step).*
3. **The radius rule's logic reappears without the rule (post hoc).**
   - Under mixed offers the drive is logged but steers nothing. Still, the more interesting the curious walker's current tile, the nearer it steps next: ρ −0.10 to −0.24, four of four seeds. The Null shows −0.01 to +0.05.
   - Under the current design that coupling is set by hand, and it appears in the Null as strongly as in the curious walker (−0.19 to −0.34).
   - Under mixed offers it is the curious walker's alone.
   - Post hoc: it needs a stated test on new seeds before it counts as a lead.
   - **Emerged:** the coupling of interest to distance.
   - *RQ2, chapters 7–8 (what the radius rule did by hand that the choice can do by itself).*
4. **Places return as short bursts, not long stays.**
   - Curious walks have 6–12 runs of five or more near steps, the Null 0–2. All last 5–11 steps.
   - Shuffling the curious walker's near steps gives 4–9 such runs, so most of the bursts come from how often it steps near. Only a little comes from near steps following each other: P(near after near) is 0.43–0.48, against a near share of 0.38–0.44.
   - The long places of the current design (median 28–137 steps) are made by the radius rule, in the Null as much as in the curious walker: P(near after near) is about 0.98 in both.
   - Under mixed offers the walk covers the most ground of the three designs: 952–962 unique cells in 1,000 steps (Null 980–983; current design 584–744).
   - **Negative result** for "places come back".
   - *RQ1, chapters 2 and 5 (dwelling against moving); RQ2, chapter 8.*
5. **The tastes for clear and dark ground grow when the offers vary more.**
   - Under mixed offers the curious walker's cloud and brightness avoidance is about twice that of the current design.
   - This fits the diagnosis behind the experiment: with eight neighbours 15 km away the offers differ little, so a taste has little to act on.
   - The Null shows no gap under any design.
   - *RQ2, chapters 6–8 (terrain against the instrument: cloud and brightness at the choice).*
6. **Measured against the world, curiosity never gets bored.**
   - Under the absolute yardstick both walkers stand on ground more novel than the median held-out tile, and so do the offers they decline.
   - The curious walker never falls below the yardstick and becomes a fixed 15 km walker: one place of about 950 steps, reach 720–2,600 km.
   - The Null falls below it on 0–31 % of steps.
   - Why the offers sit above held-out tiles is open. Either the held-out set is easier for the eyes than the land the walk crosses, or the start region is unusually rich. It was not checked.
   - As stated with prediction 193, the threshold is reported as the cause, and it was not tuned. The failure is more basic: with the anchor where it is, any threshold at or below zero would leave the walker at r_min.
   - **Negative result.**
   - *RQ2, chapter 7 (boredom as the absence of drive: against which yardstick).*
7. **The current design, with four seeds:**
   - It does not separate the walkers in share of steps at r_min: −0.04 to +0.31, 3 of 4 positive.
   - It does separate them in places: the curious walker has fewer places in four of four seed pairs, and longer ones in four of four (post hoc): median 41–137 steps against 28–68.
   - The place counts are a lead against prediction 194. The lengths need a stated test.
   - *RQ2, chapter 8 (movement readouts).*

## Against the predictions

| # | Prediction | What happened |
|---|---|---|
| 186 | Curious takes 15 and 30 km on > 40 % of steps, every seed; Null 0.20–0.30, every seed | **Wrong** for curious: 0.44 / 0.38 / 0.39 / 0.38, 1 of 4 above 40 %. **Right** for the Null (0.25–0.26). The separation is clear in every pair (+0.12 to +0.18). |
| 187 | Each curious seed has more places than each Null seed, and a longer median place; Null places rare and short (median ≤ 7) | **Partly right.** More places, yes (6–12 against 0–2). Longer, no (5.5–7 against 5–6). The Null's places are rare and short. |
| 188 | In the 5 steps before a far exit, near-minus-far novelty is lower than over the place, in ≥ 3 of 4 seeds | **Right by the letter, too thin to count.** It is lower in 3 of 4, but there are only 2–3 far exits per walk. Places are 5–11 steps, so the last five steps are most of the place. Before leaving, near offers are still 1.2–1.6 SD more novel than far ones. |
| 189 | Chosen − offered cloud negative for curious, within ±0.02 for the Null; brightness selz < −0.1 for curious | **Right.** Cloud −0.08 to −0.11 against −0.01 to +0.02; brightness −0.27 to −0.52. |
| 190 | Curious reach smaller than the Null's in ≥ 3 of 4 pairs | **Wrong.** 1 of 4. |
| 191 | e15: mean drive d of each curious seed above each Null seed | **Right.** 0.39–0.51 against 0.11–0.30. |
| 192 | e15: more steps at r_min for curious in every pair; gap ≥ 0.10 in ≥ 3 of 4 | **Right**: +0.02 / +0.21 / +0.17 / +0.29. But see 193: the gap comes from collapse. |
| 193 | e15: neither walker > 90 % at r_min or > 50 % at r_max in any seed | **Wrong.** Curious 99–100 % at r_min in every seed; Null seed 0 98 %. Cause: the yardstick (finding 6). Not tuned. |
| 194 | Current design: no consistent sign in r_min share or in places; e14 places and e15 r_min share with the curious sign in ≥ 3 of 4 | **Partly right.** r_min share: no consistent sign (3 of 4), right. Places: consistent (curious fewer, 4 of 4), wrong. e14 places: 4 of 4, right. e15 r_min share: 4 of 4, right. |

Why 186 and 187 were wrong where they were:
- I expected novelty to hold the walker in place. It holds it near, but it does not hold it still: it steps back and forth between near and middle distances.
- Why 190 was wrong: far steps are still taken on about 25 % of steps (the 494–2,000 km offers together). That is enough to carry the walker across the archive.
- Why 193 was wrong: see finding 6. The prediction anticipated the threshold, not the anchor.

## Reading the batch

- **A readout fault, fixed before scoring.** The first pass of the readout set "near" at ≤ 30.01 km, which missed the mixed design's second distance (30.2 km). The prediction names it "30 km". The cut is now 30.5 km; under the current design this changes nothing measurable.
- **The tile cache cap (15 GB) evicted about half of the offered tiles during the batch.** Brightness for prediction 189 is read from the cache, so the first pass computed it on whichever tiles were left. `fill_images.py` refetched all 31,967 evicted tiles into the image table, and brightness is now on every offer (coverage 1.00). Cloud is read from each walk's own crop log and was never affected.

## For review

- **Mixed offers are the first design in which curiosity has a shape the Null does not share.** In order:
  - near-but-restless steps (finding 1);
  - a novelty gradient over distance (finding 2);
  - interest that pulls the next step closer without a rule (finding 3);
  - stronger tastes (finding 5).
  Whether to adopt it as a premise of the wanderer is your decision. It changes the look of a walk: no long dwelling, but frequent returns to nearby ground, with jumps of hundreds of kilometres in between.
- **For film:** the dramaturgy here is rhythm, not dwelling. Bursts of near steps are broken by far jumps, and the share of near steps tracks how interesting the current tile is. A cut beside the Null would show the difference: the Null's distances are uniform.
- **The absolute yardstick (e15) needs a decision, not a tune.** The anchor sits below everything the walker is offered. One option is a yardstick from tiles at the walker's own distances. That is closer to what mixed offers do implicitly. Whether to pursue the yardstick at all is yours.
- **Post-hoc findings that need stated tests on new seeds (4–7):**
  - the coupling of interest to next distance under mixed offers (finding 3);
  - longer places for curious under the current design (finding 7).
- **Not checked:** why held-out tiles are less novel than the walk's offers (finding 6). The held-out set's composition (ocean, fill, brightness) against the offers would show it.
