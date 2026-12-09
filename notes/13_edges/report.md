# Experiment 13: does the curious walker follow the edges of the archive? — report (2026-12-09)

Decision: Moe, 2026-12-09 (write the predictions, then run the edge readout offline; no new walks). Predictions 179–185: `notes/06_characters/expectations.md`, committed at 17:55 (`6e2bad0`) before the readout. Code: `analysis/e13_edges/readout.py`. Tables: `results/` (`e12_*.csv` the test, `dryrun_*.csv` the source of the hypothesis). Walks: `runs/landsat1/e12_l1_*` (8 curious conditions × 2 seeds, Null × 2 seeds, 1,000 steps, born in the archive's first scene) and `runs/landsat1/dryrun/` (clock world, q = 1, 3 + 3 walks).

## Short version

- **Where the hypothesis came from.** In the dry runs, the curious walker stood on edge tiles 5–6 % of the time against 1–2 % for the Null, and followed edges for runs of up to 35 steps; the Null never did. An *edge tile* is one with black fill (no-data) above 1 % of its pixels, where a scene of the archive ends.
- **Following edges is not the curious walker's.** In the e12 mission walks, one Null walk spends 46 % of its steps on edge tiles, with 8 runs of 10 or more and a run of 171 steps. Only one of the 16 curious walks has a longer run.
  - How much of a walk runs along edges follows where the walk goes. Walks that stay within a few degrees of latitude have 1–6 % edge steps; walks that range widely have 9–51 %. This holds in the Null as in the curious walker.
  - The dry-run contrast was most likely geography: three start cells, one walk each.
- **What remains is a small, steady tilt in the choice.**
  - Curious walkers take edge tiles more often than they are offered them in 14 of 16 walks: 1.11 × the offered share, pooled. The Null takes them 0.99 ×.
  - The tilt survives brightness. In a conditional logit over each step's offers, fill has +0.091 per SD (95 % interval 0.062 to 0.120) with brightness at −0.183. For the Null, fill has +0.007 (−0.041 to 0.065).
  - So the pull toward edges is not just the curious walker's avoidance of bright tiles.
- **The eye at the boundary.** In e12, the crop the grid eye finds most novel sits on clear, boundary or filled crops at about chance. The prediction as stated (top crop touching a filled crop) is wrong for curious and untestable for the Null (4 tiles).
- **Which edges.** About 78 % of edge steps have their fill on the north or south side of the tile, in curious and Null alike (dry runs 76 %). These are boundaries between consecutive scenes of one pass, cut by the rule of one product per acquisition date. The swath edges (east or west) are the other 22 %.
- **Predictions:**
  - 179 wrong, 180 wrong, 181 right, 182 right, 183 wrong (Null part untestable);
  - 184 descriptive;
  - 185 open (generation 1, on the PC).

## Tables

### Per walk (e12 mission, steps from 50)

| condition | edge share s0 / s1 | offered s0 / s1 | chosen − offered s0 / s1 | runs ≥ 10 steps s0 / s1 | longest run s0 / s1 |
|---|---|---|---|---|---|
| Null | 0.460 / 0.084 | 0.463 / 0.086 | −0.003 / −0.002 | 8 / 3 | 171 / 24 |
| v1 | 0.188 / 0.445 | 0.192 / 0.413 | −0.003 / +0.033 | 2 / 5 | 101 / 295 |
| grid mean | 0.113 / 0.059 | 0.102 / 0.036 | +0.011 / +0.023 | 3 / 0 | 63 / 8 |
| grid top-4 | 0.314 / 0.020 | 0.284 / 0.018 | +0.030 / +0.002 | 6 / 1 | 97 / 12 |
| grid top-1 | 0.034 / 0.112 | 0.030 / 0.096 | +0.004 / +0.016 | 0 / 1 | 6 / 79 |
| two eyes top-4 | 0.160 / 0.007 | 0.156 / 0.005 | +0.004 / +0.002 | 2 / 0 | 66 / 2 |
| two eyes, w_glance 2 | 0.217 / 0.061 | 0.177 / 0.065 | +0.040 / −0.004 | 3 / 1 | 97 / 41 |
| two eyes, shifted schedule | 0.360 / 0.515 | 0.333 / 0.466 | +0.027 / +0.049 | 6 / 12 | 103 / 127 |
| two eyes, shuffled schedule | 0.148 / 0.095 | 0.119 / 0.075 | +0.030 / +0.020 | 4 / 3 | 16 / 12 |

### Dry runs (the source of the hypothesis, not a test)

| walk | edge share | offered | runs ≥ 10 | longest run |
|---|---|---|---|---|
| curious w000 / w001 / w002 | 0.058 / 0.057 / 0.049 | 0.044 / 0.041 / 0.041 | 2 / 3 / 1 | 18 / 35 / 12 |
| Null w000 / w001 / w002 | 0.005 / 0.016 / 0.014 | 0.004 / 0.015 / 0.011 | 0 / 0 / 0 | 2 / 5 / 7 |

### Fill against brightness (conditional logit, e12 pooled; coefficients per SD within the step, 95 % interval by bootstrap over 50-step blocks)

| walkers | steps | fill | brightness |
|---|---|---|---|
| curious (16 walks) | 15,157 | **+0.091** (0.062 to 0.120) | −0.183 (−0.211 to −0.159) |
| Null (2 walks) | 1,900 | +0.007 (−0.041 to 0.065) | +0.009 (−0.033 to 0.051) |

### The top crop on chosen edge tiles (post hoc, after 183 failed; tiles with clear and non-clear crops)

| | tiles | top crop clear (< 5 % fill) | boundary (5–50 %) | mostly fill (> 50 %) |
|---|---|---|---|---|
| e12 curious | 1,159 | 0.39 (chance 0.36) | 0.59 (0.62) | 0.01 (0.02) |
| e12 Null | 211 | 0.29 (0.31) | 0.70 (0.67) | 0.01 (0.01) |
| dry runs, curious | 366 | 0.45 (0.58) | 0.50 (0.30) | 0.05 (0.12) |
| dry runs, Null | 51 | 0.24 (0.64) | 0.45 (0.20) | 0.31 (0.16) |

Chance is the tile's share of crops in each class. The eye runs in the Null too, so this tests the eye, not the choice.

## Findings

1. **Runs along edges come from the world, not the walker.** Every walk that ranges far meets regions where most cells are edge tiles, and stays among them for long runs, whether it chooses or not. The Null's longest run (171 steps) beats 15 of 16 curious walks. The dry-run contrast that started this experiment does not survive 18 more walks. *Negative result. RQ1, chapter 5 (what the world offers at each step); RQ2, chapter 8 (movement readouts).*
2. **The curious walker leans toward edge tiles, a little and steadily.**
   - It takes them about 1.1 × as often as they are offered: in 14 of 16 walks, with at least one seed above in every condition. Both seeds are above when the radius rule is replaced by a replayed schedule (shifted, shuffled), so the lean does not need the radius loop. The Null takes them 0.99 ×.
   - The effect holds against brightness, so it is not darkness. It is small: about 9 % higher odds per SD of fill within a step.
   - **Set by hand:** the eyes; keeping the archive as stored, fill unrepaired; the 1 % edge threshold. **Emerged:** the lean toward edges.
   - Two seeds per condition: a consistent sign across conditions, not a lead.
   - *RQ2, chapters 6–8 (the artefacts of the instrument).*
3. **The eye does not single out the boundary in the mission walks.** In e12 the most novel crop of an edge tile falls on clear, boundary and filled crops at chance. In the dry runs it sits on boundary crops more often than chance (0.50 against 0.30 for curious, 0.45 against 0.20 for the Null). But that is post hoc, on 366 and 51 tiles, in a world where edge tiles are rare. So where the eye looks within an edge tile is open. *RQ2, chapter 6 (the within-tile view).*
4. **Most edges are the archive's own cut.**
   - Three quarters of edge steps have their fill to the north or south: the boundary between consecutive scenes of one pass, created by keeping one product per acquisition date.
   - The swath's east and west edges are the remaining quarter.
   - Curious and Null are alike, so this describes the world, not the walker. *RQ1, chapter 5 (the planetary image already cut into scenes).*

## Against the predictions

| # | Prediction | What happened |
|---|---|---|
| 179 | Edge share above both Null seeds, both seeds, in ≥ 6 of 8 conditions | **Wrong.** 0 of 8. The Null's range (0.084–0.460) contains most curious walks. |
| 180 | ≥ 4 curious runs of 10 or more, none for the Null; longest run above the Null's in ≥ 12 of 16 | **Wrong.** Curious 49 such runs, but the Null has 11, and its 171-step run is beaten by 1 of 16 walks. |
| 181 | Chosen − offered positive in ≥ 12 of 16 curious walks; Null within ±0.01 | **Right.** 14 of 16 (median +0.018); Null −0.003 and −0.002. |
| 182 | Fill coefficient clear of zero for curious with brightness in the model; the Null spans zero | **Right.** +0.091 (0.062 to 0.120); Null +0.007 (−0.041 to 0.065). |
| 183 | The top crop touches a filled crop more than chance, in curious and Null alike | **Wrong** for curious (0.20 against 0.21). **Untestable** for the Null (4 qualifying tiles). |
| 184 | Which side (descriptive) | 78 % north or south in curious and Null (dry runs 76 %). |
| 185 | Generation 1, curious above the Null in all 3 start-cell pairs | **Open.** The walks are on the PC; read them after its runs are sorted. |

Why 179 and 180 were wrong: they were built on three dry-run pairs, in which the Null happened never to reach edge-rich ground. Edge share is mostly where a walk is, and how far it goes, not what it chooses there.

## For review

- **For film:** "walking along the border of the data" is a pattern of the world, not of curiosity. A film of it would need its Null cut beside it, and the Null would look the same.
- **The lean toward edges (finding 2)** is the curious walker's own, but it is small and invisible on screen. It belongs with "clear over cloud" as a taste, not a dramaturgy.
- **Generation 1 (prediction 185)** can be read on the PC with `analysis/e13_edges/readout.py gen1` once `scripts/sort_runs.py --apply` has run there.
- **Within-tile attention at edges (finding 3)** would need a stated test on a set with enough edge tiles for the Null (e12 had 4 qualifying tiles).
