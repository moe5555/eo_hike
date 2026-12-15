# Experiment 18: radius by direction, reinforce and diminish — report (2026-12-15)

Decision: Moe, 2026-12-14 (a radius rule set by the walker's history of directions, relative to its heading). Brief: `notes/brief_direction_rule.md`. Predictions 216–220: `notes/06_characters/expectations.md`, committed before any code or walk (`7e98555`). Code: `agent/compass.py` (`Habit`), `agent/walk.py` (`radius_mode: direction`); tag `e18-start` (`c5407d2`). Readout: `analysis/e18_direction/readout.py`. Tables: `results/walks.csv`, `results/slots.csv`.

Walks: the e12 mission world (`stack: revisit_next`, born on 479U_839L, South Dakota, 1972-07-25), 1,000 steps, two eyes top-4, seeds 0–3 for each of {reinforce, diminish, zero} × {curious, Null}: 24 walks. Each step offers the e14 ladder (15, 30, 60, 120, 245, 490, 990, 2,000 km), one distance per direction relative to the heading. Under reinforce the most-taken direction (habit p, α = 0.05) gets 15 km; under diminish it gets 2,000 km. Under zero the order is random, which is e14 in the heading frame. There is no clock and no time offer. Last tiles fall between 1972-07-28 and 1974-01-06 (curious) and between 1972-07-27 and 1973-11-07 (Null). Readouts cover steps 51–999. In every walk, all but 0–4 moves fed the habit.

The batch stopped once on low disk (15:42; swap and Time Machine snapshots, not the cache). The three Null seed-2 walks were restarted from scratch with the tile cache moved to Touro. Cut-off copies: `runs/landsat1/e18_partial/`.

## Short version

- **The rule turns the curious walker's taste for near offers into a weak habit of direction, and the Null ignores it.**
  - Curious repeat share (same direction as the last move): reinforce 0.15–0.18, zero 0.10–0.15, diminish 0.08–0.10. Each reinforce walk is above its zero walk, and each diminish walk below it (4 of 4 each).
  - The Null stays at 0.12–0.15 under every rule, about chance (1/8).
  - The habit is weak. The stated 0.25 was not reached in any seed.
- **The habit points back, not forward** (3 of 4 seeds; the fourth, forward-left).
  - Under zero, offers behind are no more novel than those ahead, and shuttling between two cells stays at 2–3 % of moves.
  - What grows under reinforce is back at 15 km (0.05–0.08 of moves, against 0.03–0.04 under zero and 0.01–0.02 for the Null).
  - The walker takes near offers in whatever direction they lie, and reinforce feeds that back into the direction. Why it settles on back is open.
- **Diminish evens the curious walker's directions** (every slot 0.12–0.14) and pushes its repeats below chance.
  - This is mostly the rule's doing: a direction taken is pushed to the far end of the ladder.
  - What emerges is that a walker that likes near offers then turns away from its last direction.
- **The taste for distance does not change.**
  - Near share stays 0.38–0.46 under all three rules, as in e14 (0.38–0.44); the Null stays at 0.23–0.28.
  - No rule produces straight lines or circles: straightness is 0.26–0.39 everywhere.
  - Places stay short bursts (median 5–7 steps).
- **Post hoc: reinforce keeps the curious walker nearer home.**
  - Reach is 6,200–10,300 km under reinforce, against 11,800–16,300 under diminish (4 of 4 below) and 5,700–16,400 under zero (3 of 4 below).
  - The Null's reach does not change with the rule (13,800–17,300 km).
- **Post hoc, against prediction 220:** the curious walker's moves of 30–990 km lie along the descending track slightly *more* often than the Null's (10 of 12 pairs; 0.26–0.32 against 0.25–0.29, chance 0.25).
- **Predictions:**
  - 216: partly right (above its zero 4 of 4 and the Null in range; never ≥ 0.25);
  - 217: wrong;
  - 218: wrong;
  - 219: right;
  - 220: wrong, the opposite sign.

## Tables

### Per walk (steps 51–999; s0 / s1 / s2 / s3)

| rule | walker | repeat | near (≤ 30 km) | straightness (20 moves) | returns | places | reach (1,000 km) | unique cells | track-aligned |
|---|---|---|---|---|---|---|---|---|---|
| reinforce | curious | 0.16 / 0.18 / 0.15 / 0.16 | 0.38 / 0.39 / 0.39 / 0.40 | 0.33 / 0.32 / 0.32 / 0.31 | 0.041 / 0.032 / 0.048 / 0.025 | 7 / 11 / 7 / 6 | 10.2 / 8.0 / 10.3 / 6.2 | 933 / 937 / 923 / 944 | 0.26 / 0.30 / 0.29 / 0.26 |
| diminish | curious | 0.10 / 0.08 / 0.09 / 0.09 | 0.43 / 0.41 / 0.44 / 0.42 | 0.33 / 0.32 / 0.39 / 0.26 | 0.025 / 0.020 / 0.014 / 0.027 | 10 / 10 / 8 / 15 | 12.0 / 13.7 / 16.3 / 11.8 | 948 / 948 / 956 / 942 | 0.28 / 0.32 / 0.32 / 0.29 |
| zero | curious | 0.12 / 0.13 / 0.10 / 0.15 | 0.46 / 0.39 / 0.41 / 0.40 | 0.34 / 0.32 / 0.26 / 0.29 | 0.036 / 0.015 / 0.038 / 0.025 | 18 / 8 / 11 / 8 | 16.4 / 15.5 / 12.5 / 5.7 | 938 / 953 / 933 / 944 | 0.26 / 0.28 / 0.32 / 0.27 |
| reinforce | Null | 0.14 / 0.13 / 0.14 / 0.13 | 0.26 / 0.26 / 0.24 / 0.23 | 0.29 / 0.28 / 0.26 / 0.29 | 0.020 / 0.021 / 0.015 / 0.017 | 0 / 0 / 2 / 1 | 14.3 / 15.3 / 15.1 / 17.0 | 970 / 962 / 971 / 972 | 0.28 / 0.26 / 0.25 / 0.27 |
| diminish | Null | 0.14 / 0.15 / 0.12 / 0.13 | 0.25 / 0.25 / 0.28 / 0.26 | 0.31 / 0.25 / 0.25 / 0.32 | 0.020 / 0.028 / 0.016 / 0.018 | 0 / 1 / 1 / 1 | 16.6 / 16.6 / 17.3 / 17.3 | 970 / 955 / 970 / 971 | 0.25 / 0.29 / 0.26 / 0.25 |
| zero | Null | 0.12 / 0.13 / 0.12 / 0.14 | 0.26 / 0.25 / 0.26 / 0.24 | 0.28 / 0.24 / 0.29 / 0.30 | 0.016 / 0.022 / 0.015 / 0.028 | 1 / 0 / 2 / 2 | 16.1 / 16.6 / 13.8 / 14.5 | 974 / 961 / 971 / 961 | 0.25 / 0.27 / 0.27 / 0.25 |

### Where the curious walker goes (share of moves per direction; s0 / s1 / s2 / s3)

| rule | forward (0) | back (4) | most-taken direction |
|---|---|---|---|
| reinforce | 0.12 / 0.14 / 0.10 / 0.13 | **0.17 / 0.17 / 0.21 / 0.13** | back / back / back / forward-left |
| diminish | 0.13 / 0.13 / 0.12 / 0.13 | 0.13 / 0.14 / 0.13 / 0.14 | none (every slot 0.12–0.14) |
| zero | 0.12 / 0.11 / 0.13 / 0.12 | 0.14 / 0.13 / 0.15 / 0.13 | back / back-right / back / back-left (all ≤ 0.16) |

Slots: 0 forward, 1 forward-right, 2 right, 3 back-right, 4 back, 5 back-left, 6 left, 7 forward-left. The Null's slots are 0.10–0.15 under every rule.

### Why back? (post hoc; steps 51–999, s0 / s1 / s2 / s3)

| rule | walker | back at 15 km | back farther | A–B–A shuttles |
|---|---|---|---|---|
| reinforce | curious | 0.058 / 0.063 / 0.082 / 0.053 | 0.11 / 0.11 / 0.13 / 0.08 | 0.020 / 0.023 / 0.032 / 0.017 |
| zero | curious | 0.036 / 0.027 / 0.035 / 0.027 | 0.11 / 0.11 / 0.12 / 0.11 | 0.016 / 0.011 / 0.023 / 0.011 |
| zero | Null | 0.020 / 0.017 / 0.017 / 0.019 | 0.11 / 0.10 / 0.10 / 0.12 | 0.014 / 0.015 / 0.009 / 0.021 |

Novelty of offers within the step (mean of grid and glance z, minus the step's mean), curious under zero: back −0.06 to +0.03, forward −0.06 to −0.01. For offers at 15 km: back +0.30 to +0.49, forward +0.37 to +0.51.

## Findings

1. **The sign of the rule shows in the curious walker's turning, not in the Null's.**
   - Repeat share: reinforce above zero in 4 of 4 seeds, though only by 0.005 in seed 3. Diminish is below zero in 4 of 4, and below chance in 4 of 4.
   - The Null is at 0.12–0.15 everywhere.
   - The mechanism is e14's taste for near offers: under reinforce the near offer lies in the habitual direction, under diminish in a rare one. The effect is small, because the walker takes the two nearest offers on only about 40 % of steps.
   - Reinforce above zero was stated (216), so with 4 of 4 it is a lead, with a thin margin in one seed. Diminish below zero is post hoc.
   - **Set by hand:** the rule and its sign, α, the ladder, the relative frame. **Emerged:** that the walker's choices fill the rule with a direction, weakly.
   - *RQ2, chapters 7–8 (movement readouts; offer → choice against the Null).*
2. **The habit is backward, and novelty by direction does not explain it.**
   - Reinforce settles on back in 3 of 4 seeds. Under zero, back is no more novel than forward.
   - What rises is back at 15 km: a short turn-around along the line the walker came in on. Mostly this is not a return to the previous cell (A–B–A moves stay at 2–3 %).
   - In this world, a step back to a cell already seen shows its next acquisition (`revisit_next`). The prediction that back means known ground (217, 218) was wrong for that reason too: going back is not going back to the same image.
   - Why reinforce settles on back rather than forward is not established. A walker that turns around and keeps a 15 km offer behind it may simply be the stable state of the loop.
   - **Emerged:** the backward habit. *RQ1, chapter 2 (a path that keeps turning back on itself, against the line of wayfaring); RQ2, chapter 8.*
3. **The rule rearranges directions; the walker's taste is for distance.**
   - Near share, unique cells (923–956) and the length of places (5–7 steps) are as in e14 under all three rules.
   - Straightness does not separate the rules (0.26–0.39 throughout). Curious is straighter than the Null in 4 of 4 under reinforce, 3 of 4 under diminish and 2 of 4 under zero.
   - **Negative result** for "reinforce draws lines, diminish draws circles". The walks look like e14's.
   - *RQ1, chapters 2 and 5; RQ2, chapter 7.*
4. **Reinforce keeps the curious walker nearer home (post hoc).**
   - Reach is 6,200–10,300 km under reinforce, and every reinforce walk is below every diminish walk. Against zero it is below in 3 of 4; zero seed 3 is itself a short walk (5,700 km).
   - Turning back carries a walk away from its start less often. The Null's reach does not move.
   - A post-hoc hint. It needs new seeds.
   - *RQ1, chapter 2; RQ2, chapter 8.*
5. **The Null is blind to the rule** (219, right).
   - Near share, repeats, returns and straightness under reinforce and diminish all lie within the zero walks' range ± 0.03.
   - The rule changes nothing unless the choice responds to distance. So every difference above is the curious walker's.
   - *RQ2, chapter 8 (the control).*
6. **Along the track, not across it (post hoc; the opposite of 220).**
   - Among moves of 30–990 km, the curious walker's share within 22.5° of the descending track is 0.26–0.32, against the Null's 0.25–0.29. It is above the Null in 10 of 12 pairs: diminish 4 of 4, zero 4 of 4, reinforce 2 of 4.
   - The effect is small. It fits e14's finding that near offers from the same scene are the most novel: along the track, a neighbour is often still on the same pass. Not tested here.
   - A hint about the instrument: the walker leans slightly along the satellite's path.
   - *RQ2, chapter 8 (the artefacts of the instrument: the orbit as a direction).*

## Against the predictions

| # | prediction | result |
|---|---|---|
| 216 | Reinforce: curious repeat ≥ 0.25 and above its own zero in each seed; the Null 0.08–0.18 everywhere | **Partly right.** Above its zero in 4 of 4 (0.15–0.18 against 0.10–0.15; seed 3 by 0.005). Never ≥ 0.25. The Null is 0.12–0.15 everywhere, right. |
| 217 | Reinforce: the most-taken slot is forward or ±45° in each seed; straightness above its zero and the reinforce Null in each pair | **Wrong.** Back in 3 of 4, forward-left in 1. Straightness above the Null in 4 of 4, above its zero in 2 of 4. The reasoning (back = known ground) misread the world: a step back shows a new acquisition. |
| 218 | Diminish: near share below its zero in each seed; reach above its zero in ≥ 3 of 4 | **Wrong.** Near below its zero in 1 of 4; reach above in 2 of 4. |
| 219 | The Null is blind to the rule (within its zero range ± 0.03) | **Right**, for all four readouts. |
| 220 | Curious track-aligned share below the Null's in ≥ 3 of 4 pairs, in each rule | **Wrong, opposite sign.** Above the Null in 10 of 12 pairs. |

## For review

- **A weak premise.** The rule becomes visible only through the curious walker's taste for near offers, and then only as a slight turning habit. Its walks look like e14's. Whether that is worth keeping as a third radius rule is your decision. Making the habit stronger (a longer memory, or only the nearest rung by habit) would mean tuning after seeing the walks, so it would need a new stated test.
- **The backward habit** is the one figure that is new: a walker that keeps turning round on short steps under reinforce. Its mechanism is open (finding 2). If it matters for the film or chapter 2, a readout of turn-around sequences on the maps would show what it looks like.
- **Post-hoc hints that need stated tests on new seeds (4–7):**
  - diminish below zero in repeats (finding 1);
  - reinforce shortening reach (finding 4);
  - leaning along the track (finding 6).
  The track lean could also be read in the e14 and e12 walks, whose frames differ.
- **Infrastructure.** Since 2026-12-15 the tile cache is on Touro (`data/landsat1/cache` → `/Volumes/Touro/MASat/landsat1_cache`), capped at 100 GB in this batch. Steps read about 20–25 % slower than from the internal disk while e19's fetch was writing to Touro.
