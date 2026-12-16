# Hikes 29.10: expectation

Written 2026-10-29, before the first walk. Not to be edited afterwards.

Reference numbers (`runs/global_perception_1k_s0`, 1,000 steps): 430 unique tiles, 3 boredom teleports, 23 steps with a long-jump offer of which 6 were taken (26 %; chance with ~8 candidates is ~16 %), highest B before a teleport 0.58.

1. **Bored** (`patience` 0.3). Teleports rise from 3 to 15–40 per 1,000 steps. More unique tiles than the reference (500+) and the largest spread of all except possibly the Globalist. Between teleports the walk looks like the reference.
2. **Globalist** (`p_long_jump` 0.2). About 200 offers; the far tile is taken more often than chance (25–35 %), because a tile from another biome is novel against an archive built around Milan, so 50–70 long jumps. Most unique tiles, most land-cover types, and the lowest held-out MSE at the end, because the held-out tiles are drawn from the whole planet. Fewer boredom teleports than the reference: a far tile on offer keeps max interest above 0.
3. **Localist** (`patience` 0.8, `p_long_jump` 0). No long jumps by construction and 0–1 teleports, so one continuous walk from Milan, never more than ~15 km per step. Fewest unique tiles (under 350), the highest revisit share, the smallest radius of gyration, and the highest held-out MSE.
4. **Fast learner** (`lr` 3e-3). The least certain prediction. Each tile becomes familiar in fewer steps, so it moves on sooner: more unique tiles than the reference. It also forgets faster, so it returns to old tiles more than the reference does once it has been away a while. Its held-out MSE falls faster early on and is noisier later.
5. **Seeds.** Globalist and Localist differ from the reference by more than the gap between seeds of the same character. Bored probably does too. Fast learner may not.

## Part 2: 5,000 steps from Paris (added 2026-10-29, before these walks)

Bored and Globalist, seed 0, the same configs started from Paris (cell 543U_17R) instead of Milan. Written after seeing the 1,000-step seed-0 results of part 1, so these predictions are informed by them.

6. **Bored, Paris.** About 5x the 1,000-step teleport count, so 60–90 teleports. Unique tiles grow roughly linearly, because every teleport opens a new neighbourhood: 2,000–2,500. The ocean share stays high (35–50 %), because a teleport that lands at sea finds a uniform neighbourhood and stays several steps.
7. **Globalist, Paris.** About 1,000 offers and 150–180 far tiles taken, with acceptance staying near chance (~15 %). Most unique tiles of the two (2,300–2,800) and the higher colour diversity.
8. **Paris itself.** The start matters for the first ~100 steps only: the Paris basin (city, then flat farmland) is more uniform than Milan's Alps and Po plain, so both walkers leave it early, through a boredom teleport or a long jump, within the first 50–100 steps. After that, the 5,000-step walks are statistically like the Milan walks scaled up.

## Round h0111 (added 2026-11-01, before any analysis or walk of this round; brief: `notes/07_film_arc/brief.md`)

Written after reading `observations.md` and `reflection_revisits.md` and the code of `agent/`, and before computing anything new. New walks start from Paris, 1,000 steps, seeds 0–3, with `rng_mode: split` unless stated.

9. **Interesting = hard to draw (offline).** Places are compared on arrival, with the error measured against the network's held-out error at that moment, because long stays come later in a walk. Tiles of long stays are harder to draw than tiles of short places by 1.3–2×, with mean gradient and grey-level entropy at least 30 % higher, in every character that has long stays. Ocean is under 15 % of long-stay tiles and over 40 % of short-place tiles. Colour diversity within a place is higher in long stays; pooled over a whole walk it is lower, because short places sample the whole planet. The hypothesis holds, but texture alone predicts a place's length only moderately (rank correlation 0.3–0.5).
10. **Error during a long stay.** It falls and the walker stays anyway: the chosen tiles' error falls by 30–50 % in the first quarter of a long stay, then flattens, and stays above the held-out error. The walker stays because interest is measured against the last ~50 steps, not because the terrain stays hard in absolute terms.
11. **Novelty's yardstick.** I have read the code, so this is not a prediction: novelty is measured against an archive of every visit, not the replay buffer. The prediction: raw novelty falls by 30–50 % from the first to the last 1,000 steps of the Paris walks, while its rescaled form stays flat. So the signal does fade and the score cannot.
12. **Null walker against the reference (Paris, 4 seeds each).** Straight-back share 13–17 % (reference 24–28 %), revisit share 44–50 % (reference 50–56 %), unique tiles 500–560 (reference 430–520). Teleports about the same as the reference (2–6). Far tiles taken about one time in eight, against one in four. Held-out MSE and colour diversity are not distinguishable from the reference. Places and steps per place are close to the reference's, within the seed spread.
13. **The scorer's influence.** In all characters the chosen tile is the top-ranked one 35–50 % of the time, against 12–15 % for a uniform choice, and every character looks alike here because they share a temperature. So rhythm comes from the rules (patience, jump offers) and scoring adds about 7 points of revisits and 10 points of straight-back steps. The Globalist's chance-level acceptance is specific to far tiles: its neighbour choices are as far above chance as everyone else's. Its far tiles are taken nearly always or nearly never, depending on the moment, and those average out near chance.
14. **Streams.** `legacy` reproduces `global_perception_1k_s0` exactly for 200 steps. `split` gives a different walk with each seed.
    - *Added 2026-11-01, late in the round, before the check was run:* the Globalist's step-1 jump comes from the untrained network, not from shifted draws. Under `split`, with seeds 0–7 and 5 steps each, a far tile is on offer at step 1 in about 1 seed in 5 (`p_long_jump` 0.2), and is taken nearly every time it is offered. So `split` does not stop the jump, it only decides independently which seeds get one.
15. **Straight-back steps.** About 15 of the ~26 points come from geometry, which is what the null walker does anyway. Error on A rises after training on B in over 60 % of cases, but by under 10 %, and about as often when the walker does not go back, so interference explains under 15 % of events. A's raw scores are high in absolute terms in over 60 % of the excess returns, and only relatively high in under 25 %. Straight-back steps are mostly geometry plus real favourites, not an artefact.
16. **Teleport landings.** Bored: blind 8–16 teleports per walk, `best_of_k` k=3 5–10, k=8 3–7. Bursts survive at k=3 at about half the rate, and mostly vanish at k=8, though not entirely, because a novel tile can still bore the walker. Longest stay grows from 150–400 steps (blind) to 250–600 (k=8). Reference: blind 2–6, with k changing little because it teleports so rarely. The spread of ocean share across seeds narrows, from a range of about 30 points (blind) to about 15 (k=8). Places and steps per place stay about as variable between seeds as before. The most novel of k tiles will usually be bright or high-contrast land (snow, desert, cloud).
17. **Appetite.** The slope of log held-out error is negative through the first ~1,000 steps and then wavers around a small negative value, with stretches at or above zero during the longest stays, when the network forgets the planet while specialising. On the log clock (c near 100), steps 3,696–4,724 of Bored (Patagonia, 1,029 steps) get about 36 s of the 10 min on cut A, and clearly less on cut B. The two cuts differ most in the last third.
18. **Eye size.** Held-out error at step 1,000 is ordered half > current > double. The half-size eye flattens first (around step 400–600) and the double-size eye has not flattened by step 1,000, so a bigger eye ages later. That points to capacity, but 1,000 steps may be too few to separate capacity from having seen enough. Runtime about 2–3× at double size.

## Round h0311 / experiment 08 (added 2026-11-05, before any Stage 1 walk; brief: `notes/08_character_sheet/brief.md`)

Written after the Stage 0 report (`notes/08_character_sheet/observations.md`) and before any new walk. Every walk is the h0111 Reference with one key changed: Paris, 1,000 steps, split streams, seeds 0–3. Readouts are the core 17 of that report. "Taste" means the settled phase (steps 150–999), in SDs of what was on offer. Reference values (mean of seeds 0–3): places 8.75, median steps per place 103, teleports 3.5, rejected landings 0.75, far tiles taken ÷ chance 1.60, revisits beyond blind 0.18, straight-backs beyond blind 0.12, top tile beyond chance 0.42, snow/ice/cloud −0.35, brightness 0.34, texture 0.06, contrast 0.13. On the panel, surprise against texture ρ 0.58.

19. **Reference seeds 4–7.** Every core readout's mean over seeds 4–7 lies within the range of seeds 0–3, except at most two. The pooled seed SD changes by under 30 % for the choice and returns readouts. Rhythm readouts are the exception: one seed of the four will have 1–2 places, as Null s0 did, because a walk that settles early stays settled.
20. **Novelty only** (`w_g` 0). With one signal instead of two, interest has a smaller spread in z units, so at the same temperature the top tile is chosen less: 0.28–0.36 beyond chance. On the panel, progress is the signal that likes bright tiles (ρ 0.30) and dislikes texture (−0.20), so removing it makes taste lean towards texture: texture 0.15–0.35, brightness near 0 (−0.1 to 0.15), and snow/ice/cloud avoided at least as strongly (−0.35 to −0.6). Revisits and straight-backs beyond blind fall by a third. Rhythm within one seed SD of the Reference.
21. **Progress only** (`w_n` 0). The top tile is also chosen less (0.28–0.36). Taste the other way: brightness 0.4–0.8, texture below 0 (−0.3 to 0), and snow/ice/cloud avoided less (−0.2 to 0.1). Revisits beyond blind rise, to 0.20–0.30, because progress does not fall for a tile already visited the way novelty does. Rhythm between Null and Reference, as the brief guesses: fewer places (3–7), longer stays.
22. **Surprise added** (`w_e` 1). Three signals widen interest, so the top tile is chosen slightly more (0.44–0.52). The avoidance of snow, ice and cloud goes: −0.1 to +0.3, a lead against the Reference. Texture and contrast rise to 0.2–0.5. Longer stays (median steps per place 150–400) and fewer teleports (0–3), with one seed of four stuck on bright or rough terrain for over 400 steps.
23. **Habituation** (`k_nn` 3 and 30). With k = 3, a tile's own archive entries weigh more in its novelty, so returns fall: revisits beyond blind 0.10–0.15, straight-backs 0.06–0.10. With k = 30, the reverse but weaker: revisits 0.18–0.24. Rhythm, taste and the panel's surprise unchanged within one seed SD; the panel's novelty against texture is lower at k = 30 (ρ 0.30–0.40), because averaging over 30 neighbours blurs it.
24. **Attention span** (`ema_alpha` 0.005 and 0.08). At 0.005 (about 200 steps) the young phase has 0–1 teleports and the settled phase more than the Reference's; places overall within one seed SD. At 0.08 (about 12 steps), interest is always measured against the last few tiles, so boredom fires less: teleports 0–2, median steps per place over 150. Taste and returns within one seed SD for both.
25. **Decisiveness** (`temperature` 0.2 and 1.0). At 0.2 the top tile is chosen 0.60–0.75 beyond chance, revisits beyond blind 0.25–0.35, straight-backs 0.18–0.28, and every taste readout further from zero (snow/ice/cloud −0.5 to −0.8). At 1.0 the walk drifts toward Null: top tile 0.18–0.28, returns about halved, taste halved, and fewer places (3–7), as the brief guesses. Both are among the clearest effects of the round: leads on the choice and returns readouts at four seeds.
26. **Scale of attention** (`crop_px` 32 and 128). On the panel, surprise against texture is ρ 0.65–0.80 at 32 (fine texture survives, since no averaging) and 0.30–0.50 at 128 (four-by-four averaging smooths fine texture away, so brightness and large structures carry more of the surprise). In choices, texture among neighbours is preferred more at 32 (0.1–0.3) than at 128 (−0.1 to 0.1). Rhythm: no measurable effect. Held-out error is not compared with the Reference.
27. **Patience alone** (`patience` 0.8). 0–2 teleports and 0 rejected landings, places 2–6, median steps per place 200–600. Far tiles are still taken above chance (1.2–2.0). Returns beyond blind slightly higher than the Reference (0.18–0.24), because stays are longer.
28. **Wanderlust** (`p_long_jump` 0 and 0.2). At 0, places equal teleports + 1, and places 2–7. At 0.2, about 200 offers, far tiles taken ÷ chance 1.0–1.6, 30–60 places, median steps per place under 20, and 0–3 teleports, because a far tile on offer keeps interest up. Taste unchanged for both; at 0.2 returns beyond blind fall by a third, because many places last too few steps to return to.
29. **Learning speed** (`update_steps` 1 and 12). At 1, tiles stay novel longer: median steps per place 1.5–3× the Reference, revisits beyond blind 0.20–0.30, held-out error at step 1,000 1.5–3× the Reference. At 12, restless: places 12–25, teleports 6–15, and held-out error lower than the Reference in three seeds of four; at most one seed of four has a dead network (held-out flat near 0.25).
30. **Null with Bored's patience** (`choice: uniform`, `patience` 0.3). The rule fires more by itself: teleports 4–12 and places 5–13, against Null's 0.5 and 2.75. So most of Bored's restlessness comes from the boredom rule and the patience setting, not from the scorer choosing. Rejected landings fewer than Bored's (0–5), because a uniform walker does not prefer the tiles that keep interest up.
31. **Memory** (`buffer_size` 512 and 8,192). No lead on any rhythm or taste readout. At 512, revisits beyond blind rise by 0.02–0.06 ("nostalgia", v1 finding 3) and held-out error at step 1,000 rises; at 8,192, held-out error is lower in three seeds of four and returns are unchanged.
32. **Capacity** (`ae_width` 0.5 and 2; s0 from h0111). Held-out error at step 1,000 ordered 0.5 > 1 > 2 in three seeds of four. On the panel, surprise against texture is lower at width 2 (ρ 0.40–0.55): a bigger network draws texture better. Rhythm, returns and taste: no measurable effect.
33. **Stride** (`radius_km` 25). About twice the candidates. The top tile beyond chance stays near the Reference (0.38–0.46), straight-backs beyond blind fall to 0.05–0.09, because the tile just left is one of many. Unique tiles up by 20–40 % (not a core readout). Rhythm within one seed SD.
34. **Aversion to returning** (`return_cost` 0.5; `no_backstep`). With a cost: revisits beyond blind 0.06–0.12, straight-backs 0.04–0.08; top tile unchanged, since the cost is part of interest. Without straight-backs: straight-backs beyond blind are 0 by construction, revisits beyond blind fall to 0.08–0.14, and places last longer (median steps per place 120–250), since A-B-A oscillation no longer wears a place out. Taste unchanged for both.
35. **Across the round.** About half of the 24 settings show at least one lead on the core readouts beyond what chance gives (about 1.5 per setting). The Eye readouts move only for `crop_px` and `ae_width`. The choice and returns readouts move for the taste and temperature settings, and for `return_cost` and `no_backstep`. Rhythm moves for `patience`, `p_long_jump`, `ema_alpha`, `update_steps` and Null at patience 0.3.

## Experiment 09, Stage 1 (added 2026-11-08, before any Stage 1 walk; brief: `notes/09_compass/brief_e09_compass.md`)

Written after the Stage 0 report (`notes/09_compass/observations.md`, approved as proposed) and before any Stage 1 walk. Walks: the compass Reference (the e08 Reference with `nav: compass`, `drive_signal: interest_long`, r_min 15 km, r_max 2,000 km, snap floor 7.5 km), Paris, 1,000 steps, seeds 0–3, at Δ 0.35, 0.175 and 0.7. Offline, on the e08 logs, Δ 0.35 gave 59 % of steps at r_min, 9 % at r_max and 3.6 r_max episodes per 1,000 steps (median length 20 steps); a blind walker with those radii left Europe in every walk, at a median step of 500. Shares are of steps after the warm-up (step 50). Classic Reference for comparison: revisits beyond blind 0.18, straight-backs beyond blind 0.12, top tile beyond chance 0.42.

36. **Δ 0.35, the loop.** Going far restores the drive, so the walker spends less time far than the offline mapping says: 2–8 % of steps at r_max (offline 9 %), episodes at r_max of median 1–5 steps (offline 20), 1–5 episodes per 1,000 steps, and 55–75 % of steps at r_min. Every seed stays within 2 r_min until step 150. At least three seeds of four reach r_max at least once.
37. **Δ 0.35, recovery.** In every seed that reaches r_max, d rises more over the 10 steps after a step at r_max than after a step at r_min (recovery > 0).
38. **Δ 0.35, range.** Three or four seeds of four leave Europe by step 1,000, and spend 20–50 % of their steps outside it. Ocean share of the cells stood on 0.15–0.40 (classic Reference 0.18), higher than the classic walker's in at least three seeds.
39. **Δ 0.175 (half).** The walker goes far often and chatters: 8–25 % of steps at r_max, 4–15 episodes per 1,000 steps, most of them 1–3 steps long, and r_min 40–65 %. Every seed leaves Europe.
40. **Δ 0.7 (double).** r_max is reached in at most one seed of four; the 90th percentile of the step length stays under 300 km in at least three seeds; at least two seeds never leave Europe.
41. **Returns and choice (Δ 0.35).** At r_min the eight offers are almost the classic neighbourhood, so the scorer's readouts stay near the classic walker's, slightly lower because far steps break up places: revisits beyond blind 0.08–0.18, straight-backs beyond blind 0.05–0.12, top tile beyond chance 0.33–0.45.
42. **Period.** No regular rhythm: where the autocorrelation of log r has a first peak at all, it lies at 100–400 steps, and in at most two seeds of four at Δ 0.35.
43. **Cost.** 35–75 min per walk three side by side; fewer than 20 dropped candidates per walk; no walk fails. The young phase (steps 0–149) runs at classic speed, because the drive stays near 0.

Scored 2026-11-08 in `notes/09_compass/observations.md`, "Against the predictions (36–43)": 1 right (40), 1 mostly right (41), 1 partly (43), 4 wrong (36, 38, 39, 42), 1 untestable (37). No compass walk reached r_max; the Stage 0 mapping had counted on dips that followed the classic walker's own far jumps.

## Experiment 09, Stage 1 again (added 2026-11-08, before any round-2 walk; report: `notes/09_compass/observations.md`, Stage 1)

Written after the Stage 1 report and a 300-step smoke walk at Δ 0.35 (`e09_smoke_avg20_s0_s0`: one step at r_max, at step 51, then 831, 706 and 797 km; 58 % of steps at r_min, 27 % at middle radii, 35 % outside Europe). Walks: the compass Reference with the drive's averages at ~20 and ~200 steps (`drive_alpha_short` 0.05, `drive_alpha_long` 0.005), Paris, 1,000 steps, seeds 0–3, at Δ 0.25, 0.35 and 0.5. Offline at Δ 0.35, open loop: 2.6 % at r_max and 4.5 episodes per 1,000 steps on the Stage 1 compass logs, 19 % and 10.3 on the classic logs. Shares are of steps after the warm-up.

44. **Δ 0.35, the loop.** Between the two offline numbers, nearer the compass one: 2–10 % of steps at r_max, 3–10 r_max episodes per 1,000 steps, median length 1–4 steps; 50–70 % at r_min; middle radii 20–35 %. All four seeds reach r_max.
45. **Δ 0.25 and 0.5.** At 0.25: 6–20 % at r_max, 6–15 episodes. At 0.5: 0.5–4 % at r_max, 1–5 episodes, and at least three seeds of four reach r_max. The share at r_min is about the same at all three Δ (set by the sign of d, Stage 0 finding 8): within 0.1 of each other.
46. **Recovery (Δ 0.35).** Landing in new terrain brings a novelty spike, so d rises more over the 10 steps after a step at r_max than after one at r_min: recovery > 0 in at least three seeds of four.
47. **Range (Δ 0.35).** Three or four seeds leave Europe and spend 15–50 % of their steps outside it; radius of gyration 1,000–5,000 km; 2–5 continents.
48. **Returns and choice (Δ 0.35).** Far steps break up places, so returns fall below round 1's (revisits 0.16, straight-backs 0.09): revisits 0.06–0.15, straight-backs 0.04–0.09. Top tile beyond chance 0.36–0.46.
49. **Early far steps.** The drive now moves from step 20, so far steps can come right after the warm-up, as in the smoke walk: in at least four of the twelve walks the first step at r_max comes before step 150.
50. **Cost.** 25–50 min per walk three side by side (middle radii fetch at almost every step); no walk fails; fewer than 20 fetches dropped per walk.
51. **The choice.** Δ 0.35 or 0.5 is chosen, 0.35 more likely.

Scored 2026-11-08 in `notes/09_compass/observations.md`, Stage 1 round 2: 1 right (49), 2 partly (46, 50), 5 wrong (44, 45, 47, 48, 51). Δ 0.25 was chosen; the closed loop went far less often than either set of offline logs suggested, and the early far steps were a start-up effect of the drive.

## Experiment 09, the compass Reference (added 2026-11-09, before any `e09_ref` walk)

Written after the Stage 1 round-2 report and an 80-step check walk (d is 0 through step 72). Walks: `e09_ref` (Δ 0.25, the drive's averages at ~20 / ~200 steps, the drive counting from step 50), Paris, 1,000 steps, seeds 0–7. Round 2 at Δ 0.25 (drive from step 0): 4 of 4 seeds at r_max, 2.6 episodes per 1,000 (1.9 after step 60), first r_max at step 51 in three seeds.

52. **No early jump.** No step at r_max before step 70 in any seed; where a seed reaches r_max, the first time is between steps 150 and 800.
53. **The loop.** 6–8 of 8 seeds reach r_max (3–4 of seeds 0–3); 1–4 r_max episodes per 1,000 steps (seed mean); 0.75–0.90 of steps at r_min; no chattering.
54. **Range.** At least 5 of 8 seeds leave Europe; steps outside Europe 0.1–0.5 (seed mean), less than round 2's 0.54 because the walk now starts with ~150 more steps near Paris.
55. **Recovery.** Positive in every seed that reaches r_max.
56. **Returns and choice.** As round 2 at Δ 0.25, within its seed range: revisits beyond blind 0.13–0.29, straight-backs 0.07–0.17, top tile beyond chance 0.45–0.54.

Scored 2026-11-09 against the eight `e09_ref` walks (`notes/09_compass/log.md`, 2026-11-09): 3 right (54: 6 of 8 seeds leave Europe, 0.27 of steps outside it; 55: recovery 0.08–0.60 in all 7 seeds that reach r_max; 56: revisits 0.16, straight-backs 0.09, top tile 0.46, all three below round 2 but inside its range), 1 mostly right (52: no r_max before step 208; the first r_max between 150 and 800 in 6 of the 7, seed 4 at 816), 1 partly (53: 7 of 8 seeds reach r_max (4 of 4 in seeds 0–3), 0.77 at r_min, no chattering, but 5.5 r_max episodes per 1,000 steps, not 1–4). Not foreseen: in four seeds (0, 1, 4, 6), unbroken runs of 57–127 steps at r_max late in the walk. Offers at r_max carried less novelty than offers at r_min in all 7 seeds that went far, so the short average stayed below the long one until the long one came down.

## Experiment 09, Stage 2 (added 2026-11-09, before any Stage 2 walk; brief: `notes/09_compass/brief_e09_compass.md`, Stage 2)

Written after the eight `e09_ref` walks (above) and before any Stage 2 walk. Walks: Paris, 1,000 steps, seeds 0–7: the compass Null (`choice: uniform`), shifted, shuffled and fixed radius (each replays the `e09_ref` walk of the same seed), local only (r_max 15 km). Starts B (Tamanrasset) and C (Douala), seeds 0–3. Lead and result as in e08 (D10): lead = four seeds of the same sign, |mean| above half the Reference's range; result = eight seeds, at least 7 of the same sign. The compass Reference over eight seeds, for comparison: 5.5 r_max episodes per 1,000 steps (0–10.5), 0.77 at r_min, 18 places (11–27), median dwell 33 steps, radius of gyration 3,328 km (694–5,864), 586 unique cells, recovery 0.26, period 147 steps (43–321), dwell against fall ρ −0.03 (−0.49 to 0.50), revisits beyond blind 0.16 (0.12–0.19), straight-backs 0.09 (0.05–0.13), top tile beyond chance 0.46 (0.43–0.50). The aim, restated: rhythm, style, preference and clusters that differ from a Null, with as little set by hand as possible.

57. **The compass Null: the radius without choice.** The drive still moves the radius: at least 6 of 8 seeds reach r_max; 0.6–0.9 of steps at r_min. Returns and choice are gone: revisits and straight-backs beyond blind within ±0.04 (seed mean), top tile beyond chance within ±0.03, texture and contrast of the chosen cell within ±0.15. Against the Reference: leads, toward the Reference, on revisits, straight-backs and top tile.
58. **The dull far is the world's.** Median novelty of the offers at r_max is below that of the offers at r_min in at least 6 of the Null seeds that reach r_max, as it is in all 7 Reference seeds that do. At least 3 of 8 Null seeds have an unbroken run of 20 or more steps at r_max.
59. **Does going far restore the drive? (shifted radius, the main control).** Raw recovery: Reference minus shifted above 0, a lead (part of it is regression to the mean, see `recovery_at_d`). `recovery_at_d` in the shifted and shuffled walks is within ±0.1 of 0 or below it (seed mean): at the same d, a step at r_max does not raise d more than a step at r_min, because far offers are duller.
60. **Shifted radius: the rest.** Same radii in another order, so no lead between the Reference and shifted on more than one of radius of gyration, unique cells, places and median dwell; none on revisits, straight-backs, top tile or dwell against fall.
61. **Shuffled radius: the rhythm cut.** Period below 20 steps or none in at least 6 of 8 seeds. Far steps scattered, so places at least three times the Reference's (seed mean at least 54) and median dwell at most 8 steps; revisits beyond blind below the Reference's, a lead.
62. **Fixed radius** (16.5–50.7 km by seed, the geometric mean of the Reference walk's radii). Radius of gyration below 1,500 km in at least 6 of 8; below the Reference's, a lead. Revisits beyond blind 0.05–0.20.
63. **Local only.** Radius of gyration below 400 km in all eight; one or two places per walk. Returns as the Reference's, against the brief's first guess (round 1, almost all local, had 0.16 against the Reference's 0.16): no lead on revisits or straight-backs. Unique cells below the Reference's (lead). No lead on held-out error at step 1,000.
64. **Starts B and C.** Tamanrasset: uniform desert wears out faster, so the first r_max comes before step 400 in at least 3 of 4 seeds, and the share at r_max is above Paris's 0.066 in at least 3 of 4. Douala: first r_max between steps 150 and 800 in at least 3 of 4. Revisits beyond blind above 0.05 in all 8 walks.
65. **Character against the Null (the aim).** The Reference differs from the compass Null by a lead on preference (top tile, and texture or contrast) and on clusters (revisits, straight-backs), and not on rhythm: r_max episodes per 1,000 steps and period within the Null's range, no lead. The dip in the drive does not need a choice.
66. **Cost.** 48 of 48 walks finish; 15–35 min per walk three side by side; Stage 2 in under 7 h; fewer than 20 fetches dropped per walk.

Scored 2026-11-09 in `notes/09_compass/observations.md`, Stage 2: 4 right (60, 62, 63, 65), 4 mostly right (57, 59, 61, 66), 2 partly (58, 64), none wrong. The far offers' low novelty is the rule's selection, not the world's: with the radius decoupled from d (shifted, shuffled), far and near offers are about level (58). Going far does not raise the drive (`recovery_at_d` 0.025 in the shuffled walks), so the Reference's raw recovery is regression to the mean. Tamanrasset does not send the walker far sooner; once far it stays far longer (64). Not foreseen: three schedule walks lost their eye for 100–425 steps.

## Experiment 09, Stage 3a: the larger eye (added 2026-11-09, before any Stage 3a walk; brief: `notes/09_compass/brief_e09_compass.md`, Stage 3, amendments of 2026-11-09)

Walks: the compass Reference with `crop_px` 128 (~5.3 km) and 192 (~8.0 km), Paris, seeds 0–3, each with a shifted and a shuffled radius control replayed from its own walk, with the warm-up held at r_min (24 walks). Compared with `e09_ref` seeds 0–3 (the 2.7 km eye) and with Stage 2's controls. Lead as in e08 D10 (four seeds of one sign, |mean| above half the Reference's range). Held-out error compares only within one `crop_px`. The world-view readouts are read offline from checkpoints every 100 steps.

Already measured before these predictions (offline, Stage 2 walks, `results/worldview.csv`; not predictions):
- At the 2.7 km eye the land-cover probe does not beat colour and texture: balanced accuracy at step 1,000 is 0.37 (Reference) and 0.35 (Null), against 0.50 for colour and texture, and 0.40 for the untrained encoder. Below colour in 16 of 16 walks. R² of the class fractions is level with colour (0.28 and 0.26 against 0.25).
- The embedding is ordered at continental scale. Cosine distance rises from about 0.40 at 25–100 km to about 0.88 beyond 7,700 km. Tobler ρ is 0.17 (colour 0.04), and there is no plateau before 7,700–12,400 km (colour's plateau is at 3,000 km).
- Reference against the compass Null: no lead on any world-view readout.
- The baselines barely change with the eye. Colour and texture: 0.49 at 128 and 192. Untrained encoder: 0.43 and 0.41.

67. **The probe at the larger eyes.** Balanced accuracy at step 1,000 is still below colour and texture (0.49) in at least 7 of the 8 eye walks (`e09_crop128`, `e09_crop192`), between 0.33 and 0.45. It is higher at 192 than at the 2.7 km eye (same seed) in at least 3 of 4 seeds. Reason: a 192 px crop area-resized to 32×32 is closer to a colour summary of the tile, which is what the probe reads best.
68. **Geography with eye size.** Tobler ρ at step 1,000: 0.12–0.25 at both eyes, and no lead against the 2.7 km eye in either direction. The plateau distance stays at 7,700 km or more at every eye. At 2.7 km it is already at the top of what 5,000 probe cells can show, so "does the plateau grow" will read as no.
69. **The loop stays open.** In the shifted controls, `offer_n_gap` is within ±0.03 of 0 (seed mean) at both eyes. In the shuffled controls, `recovery_at_d` is under 0.1 in all four seeds at both eyes. Going far does not pay at 5 or 8 km either: the embedding already separates far from near at 2.7 km, and the gap is still 0 there, so a larger eye is not what is missing.
70. **The walk at the larger eyes.** At least 3 of 4 seeds reach r_max at each eye. Far episodes per 1,000 steps and the period lie within the 2.7 km Reference's seed range (0–10.5; 43–321), with no lead. Revisits, straight-backs and top tile: no lead against the 2.7 km eye.
71. **Controls at the larger eyes, as in Stage 2.** Shifted: no lead on range, places, returns or top tile against its own eye. Shuffled: period under 20 steps in all 4 seeds, at least 3 times as many places.
72. **No collapse.** None of the 24 walks is flagged collapsed, since the schedules no longer go far during the warm-up. If one is, it is a control.
73. **Reference against the Null, again.** Not walked at the larger eyes. At 2.7 km it is answered above (no lead), and I expect no lead at 128 or 192 either, but that is not tested here.
74. **Cost.** 24 of 24 walks finish, 15–35 min each three side by side, Stage 3a in under 3.5 h; at most 1 GB of new checkpoints in all; the offline world-view pass under 20 min.

Scored 2026-11-10 in `notes/09_compass/observations.md`, Stage 3a: 1 right (72), 4 mostly right (68, 70, 71, 74), 2 partly (67, 69), 1 not tested (73), none wrong. The larger eye does not open the loop: in the shifted controls, far offers are less novel than near ones even with the radius decoupled from d (−0.061 at 5.3 km, −0.054 at 8 km, the same on land only), not level as predicted (69). Shuffled `recovery_at_d` stays at 0.02–0.05 in seeds that go far. The plateau does not grow, and no eye beats colour. The 8 km probe is not better than the 2.7 km one (67: higher in 1 of 4 seeds). Not foreseen: the 8 km walker chooses high contrast (+0.33, lead), the larger eyes leave for r_max late (steps 678–871), and the shuffled walks read land cover slightly better.

## Experiment 09, the progress test and the long walk (added 2026-11-10, before any of their walks; log 2026-11-10)

Walks:
- `e09_progress`: the compass Reference with `drive_signal: progress_z`, the walker's own z-score of learning progress at the chosen cell, instead of interest on the long yardstick. The choice is unchanged. Paris, 2.7 km eye, seeds 0–3.
- Its shifted and shuffled controls, replayed from it with the warm-up held at r_min.
- Then walker v1, frozen by the rule in the log, alone for 15,000 steps (seed 0, checkpoints every 500 steps).

Lead as in e08 D10: four seeds of one sign, |mean| above half the compared group's range over those seeds.

Compared with, on seeds 0–3:
- The Reference: 5.8 r_max episodes per 1,000 steps (1.1–10.5), period 128 (43–218), 16.5 places, top tile 0.45, revisits 0.16, straight-backs 0.09, settled contrast 0.19.
- The compass Null: top tile 0.01, revisits −0.00, straight-backs −0.01, settled contrast −0.01. World-view at step 1,000: balanced accuracy 0.35, R² 0.24, Tobler ρ 0.11.

Offline previews (`analysis/e09/progress_offline.py`; log 2026-11-10; open-loop, not predictions):
- The progress drive replayed on the eight Reference walks goes far in 8 of 8: 4.0 episodes per 1,000 steps (1–8), first r_max at steps 377–877.
- In a schedule walk the drive steers nothing. So on Stage 2's shuffled walks, a progress d replayed is the d a progress drive would have had. Its `recovery_at_d` is 0.005 (−0.047 to +0.030), and the far − near gap in offered progress z is −0.006.

75. **The progress drive goes far.** At least 3 of 4 seeds reach r_max, and in at least 3 of those the first r_max is after step 300. Episodes per 1,000 steps are 1–10 and the share at r_max 0.02–0.15. No lead against the Reference on share at r_max, episodes, period, places or radius of gyration.
76. **Far does not pay in novelty.** In the shifted controls, `offer_n_gap` is between −0.10 and +0.03 (seed mean), and it is not above 0 in every seed that goes far.
77. **Far does not pay in progress either.** In the shuffled controls, `recovery_at_d` (now on the progress drive) is within ±0.05 in all 4 seeds. `offer_gz_gap` is within ±0.15 of 0 (seed mean) in the shifted and in the shuffled controls. The progress walk's raw recovery is above 0 in at least 3 of the seeds that go far (regression to the mean, as in Stage 2).
78. **Selection in the progress walk.** In the progress walk itself, near offers carry more progress than far ones: `offer_gz_gap` < 0 in at least 3 of the seeds that go far. Near is sampled while near progress pays. Low confidence: under the Reference this gap was +0.11 (−0.23 to +0.50).
79. **Character against the Null holds.** Against the compass Null: leads on top tile, revisits, straight-backs and settled contrast. Against the Reference: no lead on any of the four. Rhythm: no lead against the Null on episodes or period.
80. **World-view.** No lead against the Reference on balanced accuracy, R², Tobler ρ or neighbours within 500 km. Below colour and texture in 4 of 4, plateau 7,700 km or beyond. No lead against the Null on balanced accuracy or Tobler ρ.
81. **Controls.**
    - Shifted: no lead against the progress walk on gyration, unique cells, places, revisits, straight-backs or top tile.
    - Shuffled: period under 20 steps in all 4 seeds, and at least 3 times the places in at least 3 of 4.
82. **No collapse** in any of the 12 walks.
83. **Cost.** 12 of 12 finish, 15–30 min each, the batch in under 2 h. The world-view pass takes under 10 min.
84. **v1 is the compass Reference.** By the rule in the log, the progress drive does not make far pay. So v1 keeps `interest_long`, unchanged from `e09_ref`.

Scored 2026-11-10 in `notes/09_compass/observations.md`, the progress test: 5 right (76, 78, 82, 83, 84), 3 mostly right (77, 80, 81), 2 partly (75, 79), none wrong. A drive on progress does not make far pay. Shifted far − near in novelty is +0.015, as under the Reference's own controls. Shuffled `recovery_at_d` on the progress drive is 0.014. Far offers carry less progress than near (−0.16 shifted, −0.34 in the walk). So v1 is `e09_ref`. Not foreseen: the progress walker is a homebody. It makes 1.3 far bouts per 1,000 steps (lead against the Null, not against the Reference), late (steps 803–982) and long (36–73 steps), because progress stays near 0 far and the drive does not recover (75, 79). The character leads against the Null all hold. The shifted controls revisit more than the progress walk (+0.044, lead; 81).

The long walk (predictions written for v1 = `e09_ref`; if the rule picks the progress drive, 85 does not apply and the rest stand):

85. **It starts as `e09_ref_s0`.** The first 1,000 steps choose the same tiles as `e09_ref_s0`, step for step. Checkpoints draw no random numbers, and the step count changes nothing before step 1,000. The exception would be a fetch dropped in one walk and not in the other.
86. **The rhythm lasts.** There are r_max episodes in at least 12 of the 15 blocks of 1,000 steps, and 3–10 per 1,000 steps over the walk. The share at r_max in steps 10,000–15,000 is within a factor of 2 of steps 1,000–5,000. The drive is relative, so age does not make it go far more often.
87. **Novelty wears down, the drive doesn't.** The median chosen novelty in the last block is below 0.7 times that of block 2, as the archive fills with look-alikes. Held-out error at step 15,000 is at or below its value at step 1,000.
88. **Returns, choice and range.** Over the whole walk:
    - revisits beyond blind 0.10–0.25, top tile beyond chance 0.40–0.50;
    - radius of gyration 4,000–8,000 km, at least 5 continents;
    - 5,000–9,000 unique cells. That is the number of distinct tiles on the path, the material for a GAN.
89. **World-view with age.** At step 15,000, balanced accuracy is 0.33–0.48, still below colour and texture (0.50), and 0.00–0.08 above its value at step 1,000. Tobler ρ is 0.12–0.30. The plateau is 7,700 km or beyond.
90. **No collapse, and the cost.** No collapse flag over 15,000 steps. The walk takes 4–8 h alone, without a crash. Fewer than 100 fetches are dropped. The run folder is under 300 MB.

Scored 2026-11-10 in `notes/09_compass/observations.md`, the long walk: 3 right (85, 86, 90), 1 mostly right (88: top tile 0.51 and 10,002 cells, just above), 1 partly (87: held-out falls, but novelty rises, 0.41 → 0.55), 1 wrong (89: Tobler ρ falls to −0.02 and the plateau is gone from step 1,500; land cover −0.02 from step 1,000). Not foreseen: a taste for texture, contrast and snow that grows for 6,000 steps, and a drift into the high north (78 % of steps north of 50° N from step 5,000).

## Experiment 12: the two-eye walker (added 2026-11-12, before any factorial walk; brief: `notes/brief_landsat_pipeline.md`, E13–E16; log: `notes/12_two_eye/log.md`)

Walks: the short factorial on the e10 pass world in sqrt tone (`c10680m_256px_cir_sqrt`), 1,000 steps, seeds 0–1: `e12_v1`, `e12_grid_mean` (k = 16), `e12_grid_top4`, `e12_grid_top1`, `e12_two_top4` (w_glance 1), `e12_two_top4_g2` (w_glance 2), `e12_null` (two eyes, top-4, uniform choice). Plus `e12_two_top4_shifted` and `_shuffled` (e09's existing radius schedules replayed), the brief's check of the interest statistics. Then a 500-step smoke walk on the mission world.

Already seen, so not predicted: v1 is bit-identical (60 steps); a 120-step two-eye smoke walk (`e12_smoke_two_s0`) gave mean shares at the choice of glance 0.45, grid 0.34, progress 0.22, and lifts 0.49, 0.32, 0.10.

Readouts are defined in `analysis/e12/readouts.py` (written before the walks finish, not changed after). Steps before 50 are left out. With two seeds, nothing here can be a lead or result by e08's rule (four seeds). A **hint** is: both seeds of a condition lie outside the Null's two-seed range, on the same side.

The death dry run (brief D12), on logged surprise of the chosen tile before training, per source (glance; pooled grid; max grid):
- C1: surprise above its running mean + 3 running SDs (rate 0.002, cumulative until step 500), after step 150.
- C2: C1, but only after 50 steps in a row with drive d ≥ 0.
- C3: d ≤ −δ (r_max) for 20 steps in a row.

96. **Cost.** All 18 walks finish; 12–30 min each, three side by side. Two-eye walks take longer than v1.
97. **Interest decomposition** (`e12_two_top4`). Mean share at the choice: glance 0.35–0.50, grid 0.30–0.45, progress 0.15–0.30. Lift of the glance above the grid's in both seeds. In `g2`: glance share 0.50–0.70, glance lift more than twice the grid's.
98. **Stripes in the eye (within tile).** The top crop's stripe share exceeds the median of its tile's other crops in every grid and two-eye walk, the Null included: a striped crop is hard to place in memory. The ranking is the eye's, so the excess is within a factor of 2 across pooling.
99. **Stripes in the choice (against the Null).** Selection of the chosen tile's most striped crop (selz): top-1 > top-4 > mean pooling, and top-1 a hint against the Null. v1 within ±0.1. Medium confidence.
100. **The glance reads cloud and brightness.** Over offers, |ρ(glance novelty, cloud)| > |ρ(grid novelty, cloud)| in both seeds of `two_top4`. `g2` chooses cloudier tiles than the Null (a hint). Low confidence.
101. **Crop memory tires of stripes faster than v1.** Stripe selection falls from steps 50–500 to 500–1,000 in both seeds of grid top-4 and top-1, and by more than in v1. Low confidence.
102. **Fill and night.** Not testable on the pass (daylight only, fill ≤ 10 %). In the mission smoke walk, the top crop holds more fill than its tile's other crops (fill edges are novel). Low confidence.
103. **No edge pull.** The top crop is an edge crop in 0.70–0.80 of chosen tiles in every walk (chance 0.75).
104. **Patch shuffle.** Grid novelty does not change (|Δ| < 1e-5, by construction). Glance novelty of shuffled tiles is above that of the originals, median relative change above 10 %.
105. **The revisit problem does not return.** Revisit share and straight-backs in grid and two-eye walks at most 1.5 × v1's, in both seeds.
106. **The drive needs no recalibration.** Share of steps at r_max within a factor of 2 of v1's in every condition. Under the replayed schedules, far offers do not pay: far − near gap in offered interest (long yardstick) ≤ 0.1.
107. **Forgetting.** Grid error on the forgetting set at step 1,000 below step 0 for every kind and walk. Between 500 and 1,000 the sea's error rises in both top-1 walks, not in mean pooling. Low confidence.
108. **The shadow.** Over offers, Spearman(v1 shadow novelty, pooled grid novelty) ≥ 0.8 for mean pooling, 0.5–0.8 for top-1.
109. **Death dry run.** Firings of C1 summed over walks: max grid ≥ pooled grid ≥ glance. Max-grid firings land on a tile whose top crop has stripe or DN-255 share above the walk's median crop in at least 2/3. Glance firings land on cloud ≥ 0.3 or the brightest quarter in at least 2/3. C3 fires in fewer than half the walks.
110. **Mission smoke walk** (two eyes, top-4, 500 steps). 1.5–4 s a step with fetching, under 1 % of offers dropped, no crash.

**Stopped 2026-11-12, 11:23, after 6 of 18 walks** (`e12_v1`, `e12_null`, `e12_grid_mean`, `e12_grid_top4`, `e12_grid_top1`, `e12_two_top4`, seed 0 only). Moe: the wanderers walk the whole mission, not one pass. Predictions 96–110 are scored only as far as these six walks allow (no seed 1, no `g2`, no schedule controls). Seen before stopping: in `e12_two_top4_s0`, 59 % of chosen tiles have a black wedge where the cell sticks out over the pass's edge, against 21 % in the Null (log 2026-11-12).

## Experiment 12 on the whole mission (added 2026-11-12, before any `e12_l1_` factorial walk; log: `notes/12_two_eye/log.md`)

Walks: the same nine conditions on the Landsat 1 world (`world: landsat1`), born in South Dakota (cell `479U_839L`, the first scene of the archive, night), with the revisit rule (`stack: revisit_next`: a cell shows its acquisitions in date order, one more per visit; a cell whose stack has run out is not offered). Configs `configs/12_two_eye/e12_l1_*.yaml`, 1,000 steps, seeds 0–1. No full-tile rule (Moe: not for now).

Already seen, so not predicted: a 100-step two-eye smoke walk (`e12_l1_smoke_s0`): 61 of 100 steps were revisits, 39 distinct cells, all within ~30 km of the start; ranks up to 8; 39 steps on night tiles; 40 % of offers showed a later acquisition; 1.1 s a step alone, no fetch failed.

Readouts as for 96–110, computed per image (cell and acquisition), plus: revisit share (steps on an acquisition of rank > 0), dates seen per visited cell, selection of night and of rank among offers. A hint as before.

111. **Cost.** All 18 walks finish; 20–45 min each, three side by side; under 1 % of offers dropped; no failed fetch after retries.
112. **The time well.** Revisit share (rank > 0) in every curious walk above the Null's range: a hint for every condition. In the two-eye walks at least a third of all steps are revisits, and visited cells show a median of at least 2 dates. Medium confidence.
113. **The well is left.** The drive still sends walkers far: at least one bout at r_max in at least 3 of the 4 two-eye walks. Share at r_max below the Null's in the two-eye walks (a hint), since a new date keeps interest up near home. Low confidence.
114. **Night wears off.** Night tiles look alike (dark, with detector lines). From step 200 on, two-eye walks select against night offers (selz below the Null's range, a hint). Low confidence.
115. **Interest decomposition** (`e12_l1_two_top4`): glance share at the choice 0.30–0.55, grid 0.25–0.45, progress 0.15–0.30; in `g2` glance share above 0.5.
116. **Stripes.** Within the tile, the top crop's stripe share exceeds its tile's other crops in every grid and two-eye walk (as 98). Among offers, top-1 pooling selects striped tiles more than mean pooling, and top-1 is a hint against the Null (as 99).
117. **Black edges.** Where a tile has fill touching its border, the glance finds it: two-eye walks select fill (selz) above the Null's range (a hint), and the grid alone (w_glance 0) does not. Medium confidence (seen on the pass, one seed).
118. **The glance reads cloud and brightness** (as 100): |ρ(glance novelty, cloud)| > |ρ(grid novelty, cloud)| in both two-eye seeds.
119. **No edge pull** of the top crop: 0.70–0.80 (chance 0.75), as 103.
120. **Forgetting.** Grid error on the mission forgetting set at step 1,000 below step 0 for every kind and walk.
121. **Death dry run.** Max-grid surprise fires C1 at least as often as pooled grid and glance, summed over walks; its firings fall on striped, saturated or night tiles in at least 2/3.

Scored 2026-11-12 in `notes/12_two_eye/observations.md`.
- **Pass (96–110, six walks, seed 0):** 3 right (98, 101, 105), 2 mostly right (97, 103), 3 partly (100, 104, 107), 5 wrong (99, 102, 106, 108, 109), 2 superseded (96, 110).
- **Mission (111–121):** 6 right (111, 115, 116, 118, 119, 120), 1 mostly right (113), 2 partly (114, 121), 1 mostly wrong (112), 1 wrong (117).
- Not foreseen:
  - night tiles are red, not black (nir08 ~209 DN with the sun at −15°);
  - the early time well is the escape from the night start;
  - every curious walker prefers clear, dark tiles (an apparent preference for earlier acquisitions is mostly place memory: corrected after review, observations finding 2);
  - fill attracts at tile level while the top crop avoids it.

## Brief v2, Gate B: the dry runs on the clock world (added 2026-11-12, before any dry run; brief `notes/brief_landsat_v2_run.md`)

Walks: curious (`configs/gen1/curious.yaml`, walker v2 = `e12_l1_two_top4`) and the compass Null (`null.yaml`), start cells 0–2 of `configs/gen1/start_list.csv` (seeds 0–2), each until the clock reaches T_end = 1977-12-20 or a dry-run cap of 3,000 steps. Set by hand: the time offer (next pass only), the closest-date rule, the end rule, the start list, the cap.

Already seen, so not predicted: in 50-step smoke walks from start 0 (Rondônia, 4 passes at the start cell), both walkers made 4 waits and the clock reached 1974-01-01; a time offer existed in 18 % (curious) and 34 % (Null) of steps; ~1 s a step alone; the curious walker went 28 steps without any time offer.

122. **The Null ends by the clock.** At least 2 of 3 Null walks end by `time` before 3,000 steps, at 300–2,500 steps. Low confidence: it depends on how often the region offers a later pass.
123. **The curious walker waits less than the Null when it can.** P(wait | time offer available) is below the Null's (which is 1/n_offers ≈ 1/9) in at least 2 of 3 curious walks: a wait shows a place whose last image is in memory, so its novelty is low. As a result, curious walks are longer, and at least one hits the 3,000-step cap. Medium-low confidence.
124. **When it waits, it waits for weather.** Curious waits land on tiles whose cloud share differs from the tile before by more than Null waits do (median |Δcloud|). Low confidence.
125. **Clear over cloud.** Curious walkers' chosen tiles are less cloudy than their offers, for waits and moves alike (as in e12, "clear, dark tiles"). The Null shows no gap.
126. **Δt.** Pooled over walks, the most common wait is one 18-day cycle; the median Δt is between 18 and 120 days; under 5 % of waits are 1-day sidelap waits (high latitudes only).
127. **The clock is a staircase.** Every walk has at least one stretch of 25+ steps without a time offer.
128. **Yield.** Unique tiles per step ≥ 0.6 in every walk. From the dry runs, N = 10,000 needs fewer than 30 walks per condition.
129. **Compute.** 1–2.5 s a step with three walkers side by side, rising with memory size. Projected wall time for generation 1 at N = 10,000 under 72 h.
130. **No edge pull** of the top crop: 0.70–0.80 (chance 0.75), as 119.
131. **Nothing breaks.** No crash; under 1 % of offers dropped; the cache stays under its cap (12 GB) with no pinned tile evicted.

Scored 2026-11-13 in `notes/dryrun_report.md`: 4 right (125, 127, 128, 129), 1 mostly right (130), 1 partly (126), 4 wrong (122, 123, 124, 131). Not foreseen: the coverage collapse of 1973–74 and the winter gap of 1976–77; the curious walker living far from its clock; the lost green band from April 1977; curious walks stalling in late 1977.

## Brief v2, section 7: generation 1 (added 2026-11-13, before any generation-1 walk; Gate B, waiting for Moe's approval)

Parameters, pending Moe:
- **T_end:** 1977-12-20 (the brief). Open, because no curious dry run reached it in 3,000 steps.
- **Step cap:** 15,000.
- **N:** proposed 10,000 distinct tiles per condition.
- **The lost green band:** NaN, a black channel (the default).

If Moe changes T_end or N, predictions 132, 133 and 139 are restated before the walks.

Moe's expectations for generation 1: *(to be added by Moe)*.

Mine, from the dry runs (a hint in all three pairs is the bar for "holds"):

132. **Walks needed:** at N = 10,000, at most 4 curious walks and at most 8 Null walks. At least one curious walk is capped.
133. **The walker lives far from its time** (finding 2 of the dry runs holds): median |tile date − clock| is higher for curious than for the Null on at least 3 of every 4 start cells walked by both.
134. **Fewer time offers:** the share of steps with a time offer available is lower for curious than for the Null on at least 3 of every 4 shared start cells.
135. **Waits for learning:** pooled over curious walks, the progress z at waits exceeds that at moves, and the grid-novelty z at waits is below that at moves.
136. **Clear over cloud:** in every curious walk, the chosen compass tiles are less cloudy than the offered ones. Pooled over the Null, |chosen − offered| < 0.02.
137. **Interest shares** at the curious walker's choice: glance 0.35–0.40, grid 0.33–0.38, progress 0.24–0.31.
138. **The lost green band:** where walks offer tiles from April 1977 on, the curious walker selects tiles without a green channel more than the Null does (selz above the Null's range). They look unlike anything before. Low confidence.
139. **Revisits:** lower for curious than for the Null on at least 3 of every 4 shared start cells.

## The long phase (added 2026-11-13, 08:40, minutes after its walks restarted at 08:32, nothing of them read; Moe)

Curious walks on start cells 3, 4, … (seed = row). Each ends when its clock enters 1977 (`--t-end 1977-01-01`), at 20,000 tiles, or at a 40,000-step guard. Walks continue until their pooled distinct tiles reach 20,000. There is no Null.

140. **Length:** every walk enters 1977 within 500–2,500 steps (dry runs: 801–1,137). 20,000 pooled tiles need 20–40 walks and take 6–12 h with two side by side.
141. **No walk alone reaches 20,000 tiles,** and none reaches the 40,000-step guard.
142. **Far from its time:** in at least 2 of every 3 long walks, the median |tile date − clock| is above 365 days.

## Generation 1 under the Gate B decisions (added 2026-11-13, afternoon, before any generation-1 walk; nothing below has been run)

Parameters (Moe, Gate B, 2026-11-13; `notes/brief_landsat_v2_run.md` §§2, 3, 7 and the handoff; configs `configs/gen1/curious.yaml`, `null.yaml`):
- **q = 0.10** (thinned time offer, the same for the Null), calibrated so a curious walk ends at roughly 8,000–15,000 unique tiles (`notes/gen1/time_offer_rule.md`).
- **Lingering** from 1977-01-01; **T_end** 1977-12-20; **step guard** 40,000.
- **N = 10,000** unique tiles per condition. One walk per condition; a second wanderer only if the first ends short of N. Every walk runs to its end; only the package is cut at N.
- **The lost green band** stays (a black green channel). Nothing is cut from the data.
- **The era confound** is a stated limitation, not matched.

Predictions 132–139 assumed q = 1 and many walks per condition. They are superseded and will not be scored. Moe delegated the expectations for generation 1 to me (2026-11-13). Mine follow, from the dry runs and the 11 q = 1 curious walks. With one walk per condition, every curious-against-Null item is a single pair: a hint at most.

### The walks

143. **Curious needs two walks.** Curious w000 (start cell 0) ends by `linger` at 5,000–9,000 unique tiles; its tiles to 1977 are 4,000–8,000 (549 / q = 5,490 if the clock's pace scales with q). w001 brings the pool to 10,000. Neither curious walk is capped.
144. **The Null needs one walk and runs long.** Null w000 is capped at 40,000 steps (or ends by `linger` after step 30,000), with at least 25,000 unique tiles. Its package is cut before step 15,000.
145. **The era confound is large.** The Null package's last clock date is before 1974-07-01. The curious package reaches 1977: at least 5 % of its tiles are encountered with the clock ≥ 1977-01-01.
146. **Thinning works as built.** In both conditions, steps where the time offer came through / steps where a later pass existed = 0.08–0.12. For curious, P(wait | offered) is within a factor of 2 of its dry-run value.
147. **The lost green band enters only the curious package:** 1–10 % of its tiles are from April 1977 on (no green channel). None in the Null package.
148. **Far from its time:** the curious walk's median |tile date − clock| is above 365 days and above the Null's.
149. **Waits for learning:** in the curious walks, the progress z at waits is higher than at moves.
150. **Clear over cloud:** the curious walker's chosen compass tiles are less cloudy than those offered; for the Null, |chosen − offered| < 0.02.
151. **Revisits use up ESS:** with encounter counts alone as weights, the curious package's ESS is 0.78–0.88 N (dry runs: 0.81–0.85).

### The GANs (first set, before the walks; Phase A on the PC may restate them, dated, before Phase B)

152. **Weights at ESS = 0.5 N:** τ = 2–4.5 (dry runs: 2.3–3.9); the top 10 % of tiles hold 0.24–0.32 of the weight and the top 1 % hold 0.05–0.08; max/median weight 20–45.
153. **The heaviest 64 tiles** are darker and more striped than the curious package as a whole, and not cloudier (e12's taste for clear, dark tiles and the eye's pull towards stripes). Low confidence.
154. **Quirks in the samples** (scored once Moe has decided the observer on samples): both GANs produce rare quirks (fill wedges, stripes) less often than their training sets have them. G1-curious flattens them less than G1-null. Low confidence.
155. **The 1977 colour cast:** G1-curious produces green-less tiles at 0.5–2× their weighted share in its training set; G1-null produces none.
156. **Diversity:** G1-curious has lower recall than G1-null against its unweighted training set. Against the weighted reference, at least half of that gap disappears.
157. **Augmentation and memorisation:** final ADA p is 0.2–0.6 for both, higher for G1-curious. Neither GAN copies tiles: the median nearest-neighbour distance from samples to training tiles is at least the training set's own median. G1-curious sits closer to its heaviest tiles than to its lightest.

## Generation 1, GAN Phase A measured (added 2026-11-14 01:52 by the pipeline on the PC, before G1 training; nothing trained yet)

Measured, not predicted (gen/g1_gan.py; runs/g1/gan/):
- **Weights at ESS = 0.5 N:** tau = 3.665; ESS = 5000 (0.500 N); limit with encounter counts alone 0.836 N; top 1 % of tiles 0.056 of the weight, top 10 % 0.237; max/median 69.9.
- **Throughput:** 25.67 s/kimg per run, mode alternating in chunks of 400 kimg (cfg auto, 128 px; the probes: runs/g1/gan/probe.json); custom ops: {'curious': {'bias_act_plugin': 'ok', 'upfirdn2d_plugin': 'ok'}}.
- **Budget:** 3,840 kimg per run (the same for both): datasets 0.06 h + training 56.8 h + readouts allowed 2.0 h <= 60 h.
- Predictions 152-157 stand as written; they are scored against these measurements in the GAN report.

## G1 latent walks (added 2026-11-14, before any latent walk; brief `notes/brief_g1_latent_walks.md`; Moe's decisions of 2026-11-14)

A fresh curious wanderer walks G1-curious, a fresh Null wanderer walks G1-null: z-sphere, eight offers in a random plane at an angle set by the drive, snapshots (960, 1,920, 2,880, 3,840 kimg) as time, q = 0.10, N = 10,000 tiles. One walk per GAN: hints, never leads. Mine:

158. **Calibration:** a 15 km step corresponds to α_min between 2° and 15° on both GANs; G1-curious needs the smaller angle (its training tiles changed more per step: the curious walker's moves were shorter, 16 km against 18–20 km median, but its tiles more varied). Low confidence on the order.
159. **Time:** both walkers reach the last snapshot (3,840 kimg) before step 1,500; when a later snapshot is offered, the curious walker takes it about as often as the Null (within a factor of 1.5), as in the real walks (0.114 against 0.134).
160. **Movement:** both spend most steps near α_min (median α < 1.5 α_min). At the end, the curious walk is closer to its start on the sphere (smaller angle from z0) than the Null's. Low confidence.
161. **Clear over cloud, in a GAN's world:** the curious walker chooses offers with a lower white share (pixels at or near 255 in all channels; a colour statistic, not the cloud detector) than it is offered; for the Null, |chosen − offered| < 0.01.
162. **Stripes:** the curious walker chooses offers with higher row roughness (banding along rows) than offered; the Null shows no gap. Low confidence.
163. **Interest at the curious choice:** glance 0.34–0.42, grid 0.32–0.40, progress 0.20–0.32 (the real walks: 0.38 / 0.35 / 0.26).

*Note, 2026-11-14 evening, still before any latent walk.* After 158–163 were written, Moe chose the calibration observer: colour character (mean and spread per CIR channel), not 32 × 32 pixel layout. Test calibrations on intermediate snapshots, which are not the ones the walks will use, gave α_min 17.3° (curious, 1,204 kimg) and 13.9° (Null, 920 kimg). The pixel observer, logged alongside, would have given 74° and 36°. CPU test walks of 50–120 steps showed that in 512 dimensions the angle from the start passes 70° within about 50 steps and sits near 90° after about 100. So "closer to its start at the end" (160) will be decided near 90°. These are tests, not results. 158–163 stay as written and are scored as written; 158 was stated for the pixel observer, and the report says so.

## Generation 2: the first turn of the recursion (added 2026-11-16 09:10, before any G2 package or training; Moe's decisions of 2026-11-16)

G2-curious is trained on the G1-curious latent walk (weighted by interest at encounter, ESS 0.5 N); G2-null is trained on the G1-null latent walk (unweighted). Same rules as G1: N = 10,000, 3,840 kimg, alternating 400 kimg chunks, snapshots as time, fresh walkers in G2 afterwards. One path and one training seed per condition: hints, never leads. Mine:

164. **Weights:** with one encounter per tile (a latent walk never revisits), ESS = 0.5 N is reachable. τ falls between 1.5 and 4; the top 10 % of tiles hold 0.20–0.30 of the weight.
165. **Narrowing:** both G2s are less varied than their G1s. The spread across 5,000 samples (standard deviation of brightness, and of the mean of each channel) is lower in G2 than in G1, for both conditions.
166. **Drift towards the apparatus (RQ3):** G2-curious samples have a higher mean row roughness and a higher share of green-band-dark images than G1-curious samples. G2-null stays within ±20 % of G1-null on both. Colour and texture statistics, labelled as such. Low confidence.
167. **Augmentation:** the final ADA p of each G2 is within a factor of 1.5 of its G1's (G1: curious 0.161, null about 0.14).
168. **Calibration in G2:** α_min of each G2 lies within 30 % of its G1 value (the same real 15 km reference ρ, measured on the new GAN).

## Generations 3 and 4, and the recursion as a whole (added 2026-11-17 13:00, during G2 training, before any G3 package; Moe's decisions of 2026-11-17)

Moe, 2026-11-17: after G2, G3 and G4 run unattended at the same rules (3,840 kimg, the real 15 km step as the calibration reference, four kept snapshots as time), then a learned Landsat 1 upscaler, then a stop for review. Readout: `analysis/recursion/readouts.py`, each generation against the real G1 package of its condition (32 px pixel space; colour and texture statistics, labelled as such). One GAN and one walk per condition per generation: hints, never leads. Mine:

169. **Coverage of the real world falls with each generation:** recall against the real G1 package is lower in G4 than in G2, and lower in G2 than in G1, for both conditions. The curious loop loses faster: its G4 recall is a smaller fraction of its own G1 recall than the null loop's.
170. **Collapse, by the rule set by hand here:** recall against the real G1 package below half of G1's AND the median nearest-sample distance below 70 % of G1's. Neither loop meets it by G4. Low confidence: the rule is a premise, not a finding, and four generations may be too few.
171. **The apparatus in the curious loop (RQ3):** G4-curious has a higher mean row roughness than G1-curious (G1: 1.66) and higher than G4-null. The null loop's row roughness stays within ±20 % of G1-null's (0.98). Colour and texture statistics. Low confidence.
172. **Time in later walks:** in the G3 and G4 latent walks, both walkers again reach the last snapshot within the first 3 % of their steps.
173. **The upscaler:** on held-out grid cells, the learned 128 → 178 upscaler beats bicubic by at least 1 dB median PSNR; on GAN samples it adds scan-line texture where the sample already has some.

## Generation 5 (added 2026-11-24 12:20, during the upscaler, before any G5 package or training; Moe's decision of 2026-11-24)

Moe, 2026-11-24: one more generation at the same rules ("G5 at the same rules": the G4 latent walks as packages, 3,840 kimg, fresh walkers in G5, then the recursion readout over G1–G5). chroma_y (`analysis/recursion/chroma_stripes.py`) was chosen post hoc after G3; stated here before G5, it is used as an observer for 174 and 175. One GAN and one walk per condition: hints. Mine:

174. **The GANs keep adding stripes on their own:** chroma_y of each G5 GAN's samples is ×1.03–1.25 of its package (the G4 walk tiles: curious 16.07, null 8.90), as G4 did (×1.14, ×1.10).
175. **The walks stay neutral to stripes:** in the G5 latent walks, ρ(chroma_y, interest) is below 0.10 for both walkers, and each walk's tiles are within ×0.95–1.10 of its GAN's samples in chroma_y.
176. **The null loop keeps drifting, the curious loop does not:** G5-null precision against the real G1 package is below G4-null's (0.241); G5-curious precision stays within 0.22–0.28. Neither loop meets the collapse rule (170).
177. **Colour narrows again:** the SD of brightness across samples is lower in G5 than in G4 for both (curious 11.9, null 31.6). Low confidence for curious, which barely moved from G3 to G4.
178. **Time and boredom in G5 walks:** both walkers reach the last snapshot within the first 3 % of steps, and the Null's time path is again steps 27, 244 and 276. 90° jumps stay below 8 % of steps for both.

*2026-11-25: G5 ended early by Moe's decision (training stopped at 2,252 and 2,004 kimg, no readouts). 174–178 are not scored and stay open.*

## Experiment 13: does the curious walker follow the edges of the archive? (added 2026-12-09 17:55, before the edge readout; Moe's decision of 2026-12-09)

Moe, 2026-12-09: write the predictions, then run the edge readout offline on existing walks. No new walks. Code: `analysis/e13_edges/readout.py`; results in `notes/13_edges/`.

**What was seen before these were written.** The hypothesis comes from the dry runs (3 curious and 3 Null walks, q = 1), read on 2026-12-09 at about 17:30:
- edge steps 5–6 % for curious against 1–2 % for the Null;
- runs of 10 or more consecutive edge steps: 1–3 per curious walk, none for the Null;
- fill chosen above offered in 16 of 18 blocks of about 500 steps.

The dry runs are therefore not a test. Also seen before: the e12 report's tile-level fill selection table (selz per condition, `notes/12_two_eye/observations.md`). **Not seen:** any edge share, edge run, brightness-controlled fill effect or crop-level adjacency in the e12 mission walks (`e12_l1_*`, 8 curious conditions × 2 seeds, Null × 2 seeds, 1,000 steps each).

**Definitions, fixed here.**
- An *edge tile* has fill (no-data pixels in the archive as stored) above 1 % of its pixels.
- An *edge run* is a maximal run of consecutive chosen edge tiles.
- Steps from 50, as in e12.
- Hint: both seeds of a curious condition outside the Null's two-seed range, on the same side (CHARTER).

179. **Edge share (e12 mission):** the share of steps on edge tiles is above both Null seeds, for both seeds, in at least 6 of the 8 curious conditions.
180. **Edge runs:** pooled over the 16 curious walks there are at least 4 edge runs of 10 or more steps; the two Null walks have none. In at least 12 of the 16 curious walks, the longest edge run is longer than the longer of the two Null walks' longest runs.
181. **Choice beyond what is offered:** chosen minus offered edge share is positive in at least 12 of the 16 curious walks, and within ±0.01 in both Null walks.
182. **Not darkness (the main competing explanation):** in a conditional logit over each step's offers with fill and brightness (both z-scored within the step), the fill coefficient for the pooled curious walks is positive, with a 95 % interval clear of zero (bootstrap over blocks of 50 steps). For the pooled Null walks the interval spans zero. Low confidence, about even odds: the curious walkers select against brightness, and fill is black.
183. **The eye looks at the boundary, in both walkers:** on chosen tiles with partial fill (more than 1 % of the tile, at least 4 crops below 5 %), the top crop is a crop below 5 % fill that touches (4-neighbour) a crop above 50 % fill more often than the tile's other crops below 5 % fill do. This holds for the pooled curious walks and the pooled Null walks alike, since it tests the eye and not the choice.
184. **Which edge** (descriptive, no prediction): the share of edge steps whose fill lies on the east or west side of the tile (the swath edge) against the north or south side (a scene boundary within a pass, cut by the one-product-per-date rule), for curious and Null.
185. **Generation 1 (the PC, to be read once its runs are sorted):** the curious walk is above the Null on edge share and on chosen minus offered in all 3 start-cell pairs, and has more edge runs of 10 or more steps in at least 2 of the 3.

*Scored 2026-12-09 (`notes/13_edges/report.md`): 179 wrong, 180 wrong, 181 right, 182 right, 183 wrong (Null part untestable, 4 tiles), 184 descriptive (78 % north or south, curious and Null alike). 185 open (the PC).*

## Experiments 14 and 15: giving curiosity the shape of the walk (added 2026-12-09, before any e14 or e15 walk; only 70- and 100-step smoke walks run, not read; Moe's decision of 2026-12-09)

Moe, 2026-12-09: set up both, mixed-distance first. Diagnosis (in conversation, from e12 and the dry runs): the curious walker takes the best offer 4 × as often as chance, but its eight offers sit 15 km away and differ little (novelty SD/mean 0.13–0.20). The radius rule, keyed to a drive z-scored against each walker's own past, gives the Null the same rhythm.

**Design.**
- World: the e12 mission (`stack: revisit_next`, born in South Dakota), 1,000 steps, two eyes top-4. Seeds 0–3 per condition (CHARTER: four seeds for a lead).
- Current design: `e12_l1_two_top4` and `e12_l1_null`, seeds 0–1 existing plus 2–3 new.
- **e14, mixed distance** (`radius_mode: mixed`): each step one offer at each of eight radii, log-spaced from 15 to 2,000 km (15, 30, 60, 120, 245, 490, 990, 2,000 km), in a fresh order over the bearings. The choice sets the distance; the drive is logged but steers nothing.
- **e15, absolute yardstick** (`drive_signal: novelty_abs`, `drive_norm: raw`):
  - the drive is the short average of log(novelty of the chosen tile / median novelty of the 200 held-out tiles), over both eyes;
  - r_min at d ≥ 0, r_max at d ≤ −ln 2 (set by hand: where it stands is half as novel as the world at large);
  - the radius rule is otherwise kept.
- Readouts: steps from 50. "Far" = a step of 490 km or more. A *place* = a maximal run of steps of 30 km or less, at least 5 steps long.

**Set by hand** (premises of these variants): the eight radii and their spacing (e14); the yardstick, the ln 2 threshold and novelty without progress in the drive (e15). **To emerge:** everything below.

**e14, mixed distance**

186. **Distance becomes the walker's.** The curious walker takes the two nearest radii (15 and 30 km) on more than 40 % of steps in every seed. The Null takes them close to 2/8 of the time (0.20–0.30) in every seed.
187. **Places come back, and only for curious.** Each curious seed has more places than each Null seed, and a longer median place. The Null's places are rare and short (median at most 7 steps).
188. **Leaving is learned, not ruled.** Within a curious place, the novelty of the near offers (15–30 km) falls relative to the far ones (≥ 490 km). In the 5 steps before a curious walker leaves a place by a far step, the near-minus-far novelty difference (z within step, pooled grid and glance novelty) is lower than over the place as a whole, in at least 3 of 4 seeds.
189. **The tastes survive.** Chosen minus offered cloud is negative for each curious seed and within ±0.02 for each Null seed. So is brightness, by selz below −0.1 for curious.
190. **Reach.** The curious walker's maximum distance from the start is smaller than the Null's in at least 3 of 4 seed pairs. Low confidence: far offers may often be the most novel (as in the Sentinel-2 rounds, where far tiles were "mostly dismissed and occasionally overwhelming").

**e15, absolute yardstick**

191. **The drive separates the walkers.** The mean drive d (steps from 100) is higher for each curious seed than for each Null seed.
192. **Rhythm separates too.** The curious walker spends more of its steps at r_min than the Null, in every seed pair. The gap is at least 0.10 in at least 3 of 4 pairs; under the current design the gap is −0.04 and +0.31 (e12 seeds 0–1, curious minus Null).
193. **No collapse into either end.** Neither walker spends more than 90 % of its steps at r_min or more than 50 % at r_max, in any seed. Low confidence: the ln 2 threshold was set without calibration; if it fails, the threshold is reported as the cause and not tuned after seeing the walks.

**Both**

194. **Against the current design (new seeds 2–3 included):** in e12_l1, the curious-minus-Null gap in share at r_min and in place count has no consistent sign over the four seed pairs. In e14 (places) and e15 (share at r_min) it has the curious sign in at least 3 of 4.

*Scored 2026-12-09, 23:45 (`notes/14_mixed/report.md`): 186 wrong for curious (0.38–0.44, 1 of 4 seeds above 40 %), right for the Null; 187 partly right (more places, not longer ones); 188 right by the letter, too thin to count (2–3 far exits per walk); 189 right; 190 wrong; 191 right; 192 right (through collapse); 193 wrong (curious 99–100 % at r_min: the yardstick's anchor, not tuned); 194 partly right (current-design places have a consistent sign: curious fewer in 4 of 4). Readout fixes before scoring: "near" cut at 30.5 km so the 30.2 km slot counts; brightness on all offers after refetching the tiles the cache cap had evicted.*

## Experiment 17: an LLM names the area, the wanderer takes the most novel of 1,000 (added 2026-12-11, 11:55, before any full walk; one 3-step smoke walk with 100 offers was run and seen: it took a night full-fill tile twice and a full-cloud tile once)

Moe, 2026-12-11 (`notes/brief_landsat_llm.md`; decisions in conversation): the LLM gets coordinates and the area's novelty only; the wanderer takes the argmax of interest with the e14 eyes, grown live; controls are a random area picker and a neutral prompt; the e12 mission world, 50 steps, 2 seeds per condition. Mistral 7B (Ollama, local) for now.

**Design.** `agent/llm_walk.py`, `configs/17_llm/e17_llm.yaml`. Five conditions: `curator`, `geographer`, `media_archaeologist` (the brief's prompts; the third's "You are a geographer" read as a typo), `neutral` (same LLM, no lens), `random` (no LLM: a uniformly drawn cell as centre, radius log-uniform in 15–2,000 km). Each step: up to 1,000 cells drawn uniformly from the area, each at its next acquisition; argmax of interest (glance + grid + progress z); feedback = mean interest over the area's offers. Seeds 0–1, born on 479U_839L. **Two seeds per condition: every result below is a hint at most.**

**Set by hand** (premises): the prompts and the task text, the feedback, the LLM and its temperature (0.7), 1,000 offers, argmax, the radius clamp, 50 steps. **To emerge:** everything below. "Quirky" = fill > 0.5, cloud > 0.5 or night.

195. **The extreme is the apparatus.** In every walk (10 of 10), the chosen tiles are quirky at least twice as often as their areas' offers. The smoke walk prompted this; it is stated so that the full walks can contradict it.
196. **The eye tires of each quirk.** The memory learns what it took, so quirky choices thin out: in at least 8 of 10 walks the quirky share of choices is lower in steps 26–50 than in steps 1–25. Low confidence: there are many kinds of oddity, and each area may bring a new one.
197. **The image choice outweighs the area choice.** Over all offers of a walk, less than 25 % of the variance of interest lies between steps (between areas), in every walk.
198. **The lens does not reach the eye.** For each persona, chosen-minus-offered fill, cloud and night shares fall within the range of the neutral and random seeds (4 walks). The personas differ in where they send the wanderer, not in what it takes there.
199. **The LLM ignores the feedback.** In each LLM walk, the Spearman correlation between an area's novelty and the distance to the next area's centre is within ±0.3. Low confidence: the task text tells it what the number means.
200. **The LLM repeats itself; chance does not.** Each LLM walk has at most 30 distinct area centres (rounded to 1°) in 50 steps; each random walk has 45 or more. Areas without images (fallbacks) take less than 10 % of steps in each LLM walk.
201. **Chance finds more novelty.** The mean area novelty of each random seed is above that of every LLM seed (persona and neutral), because random areas are far apart and the LLM's are near each other.

### Experiment 17, seeing (`e17_vlm`; added 2026-12-11, 13:00, before any seeing walk; the blind Mistral curator's seed 0 had been seen and read, and its seed 1 was stopped at step 30)

Moe, 2026-12-11: Mistral is replaced by Gemma 3 4B (multimodal, Ollama), which sees the last 9 images the wanderer kept (a 3 × 3 sheet, newest outlined; at step 1 the start image) and says in one sentence what it sees in the newest (`seen`). Everything else as `e17_llm`; predictions 195–201 apply to these walks as well. Set by hand, in addition: the sheet (9 images, the walker's own false colour, labelled by step), the sentence that explains the false colour, and the `seen` field.

202. **Seeing loosens the region.** Each seeing curator walk names more distinct area centres (rounded to 1°) than the blind curator's 8, and at least one centre more than 1,000 km from the start.
203. **The lens speaks.** In each persona walk, at least half the `reason` fields refer to what is seen or to the lens (colour, form, pattern, texture, landscape, landform, river, signal, artefact, sensor, scan and similar), against 4 of 50 for the blind curator.
204. **Gemma sees the apparatus.** Over the steps where the newest kept image is striped (stripe > 0.05 in any band) or mostly fill, its `seen` sentence names the artefact (stripe, line, band, noise, glitch, black, error, distortion, artefact or similar) in at least half, pooled per persona.
205. **The lens still does not reach the eye.** As 198: for each persona, chosen-minus-offered fill, cloud, night and stripe shares fall within the range of the neutral and random seeds.
206. **The media archaeologist goes looking for the apparatus.** Its walks take striped or fill tiles more often than the curator's and the geographer's, in both seeds. Low confidence: it chooses areas, not images, and stripes are where they are.

### Experiment 17, the world task (`e17_world`; added 2026-12-11, 13:50, after the seeing curator's two walks and a 10-step test of this variant with 100 offers, seen)

Moe, 2026-12-11: "I would like Gemma to want to select new locations, as it should want to find interesting images that cover the planet." In `e17_vlm` Gemma named 15 km, the first number in the prompt, at every step of both curator seeds (7–8 offers, not 1,000), so those walks are records of the anchoring, not of the design. Here, set by hand: the aim in the task text (a collection covering the planet, going back near an earlier area wastes a step, low novelty means go somewhere very different), a fixed 300 km area (the random picker uses it too), a map of the archive with the areas chosen, and the place's name in the reply. The 10-step test went Ruhr, Iceland, Kamchatka, Amazon, Patagonia, Tibet, Sahara, Namibia, Atacama, Atacama. Predictions 195–201 and 203–206 apply to these walks as well.

207. **The LLM covers the planet, at least as well as chance.** Each LLM walk's area centres fall in at least 12 distinct 30° × 30° boxes over 50 steps. The random walks reach about as many.
208. **The canon.** The LLM's places are the atlas's famous landscapes: at least 10 place names (normalised by hand) recur between the two curator seeds.
209. **Captions read the place, not the image.** Over the steps whose newest kept image is mostly cloud or fill (> 0.5) or striped, the `seen` sentence names the cloud or artefact in fewer than half, per persona. This is the reverse of 204, because the place's name now primes what Gemma expects to see.
210. **The eye's taste survives the world tour.** In each walk, chosen-minus-offered cloud share is negative after step 10 and stripe share is positive, as in the blind curator's second half.

### Experiment 17, curious against Null in the world task (`e17_world` against `e17_world_null`; added 2026-12-11, 15:40, after two curious curator walks and one neutral walk were seen)

Moe, 2026-12-11: "use the Gemma as the same and then do a null versus curious wanderer comparison… We're interested in the algorithmic search, less the LLM-powered part of it." Gemma 3 4B, the world task and the curator prompt are held fixed, word for word, including "keeps the one most novel to it". The curious wanderer takes the argmax of interest among the 1,000 offers; the Null takes one at random (stream `choice`). The Null's eyes still score, train on what it takes and remember it, and the area novelty Gemma is told is the Null's. Seeds 0–3 per condition (the curious seeds 0–1 exist). Gemma is not strictly reproducible under Ollama on the Mac: the same prompt and seed gave a different first area. Seeds fix the wanderer, not the LLM. Set by hand: everything in `e17_world`, plus the uniform choice. **To emerge:** below. Predictions 195–201 and 207–210 are not re-stated; these are the comparisons.

211. **The opening is the curious eye's.** In its first 10 steps each curious walk takes at least 3 quirky tiles (fill > 0.5, cloud > 0.5 or night); each Null walk takes fewer than in its seed's curious walk.
212. **The eye's taste is the curious wanderer's alone.** Taken-minus-offered cloud share (steps from 11) is below −0.10 for each curious walk and within ±0.05 for each Null walk.
213. **Dwelling is Gemma's, not the eye's.** The Null walks dwell as the curious ones do: the share of steps staying within 600 km and the longest stay of each Null walk fall within the range of the curious walks (0.57–0.59 and 10–21 steps for seeds 0–1, to be widened by seeds 2–3). Low confidence: Gemma sees what the wanderer kept and is told its novelty, so the loop could carry the eye's difference into the path.
214. **Antarctica is the curator's, not the eye's.** Each Null walk spends at least 8 steps with its area centre south of 60° S.
215. **The loop carries the eye into the path a little.** The Null's area novelty falls less over the walk than the curious wanderer's, because its memory holds typical tiles. Steps 41–50 minus steps 1–10 is less negative for each Null walk than for its seed's curious walk.

*Scored 2026-12-11, 19:55 (`notes/17_llm/report.md`, 4 seeds per condition): 211 wrong by the letter (curious 3–6 quirky in steps 1–10, all ≥ 3; the Null fewer in 3 of 4 pairs, equal in seed 3); 212 wrong by the letter (curious seed 2 at −0.0998 against the −0.10 line; Null −0.05 to +0.04, all within ±0.05; all four curious below every Null); 213 wrong (Null seeds 1–2 at 0.51 against the curious 0.57–0.59; Null 1's longest stay 5 against 8–21); 214 wrong (Null 7, 0, 8, 16 steps south of 60° S); 215 wrong (2 of 4). 207 right for curious seeds 2–3 and all Null walks (14–19 boxes); 210 right for cloud in 4 of 4, stripes in 3 of 4 (seed 0 −0.12). 195 wrong in every walk that ran (curious quirky taken 0.10–0.18 against 0.27–0.35 offered). 196–206 not tested: the persona comparison was dropped (Moe, 2026-12-11).*

## Experiment 18: radius by direction, reinforce and diminish (added 2026-12-14, 10:40, before any e18 code or walk; Moe's decision of 2026-12-14)

Design: `notes/brief_direction_rule.md`. The e14 ladder (15–2,000 km), assigned to the eight slots relative to the heading by the walker's habit p (α = 0.05): reinforce (most-taken slot nearest), diminish (most-taken slot farthest), zero (random, e14 in the heading frame). Curious and Null, seeds 0–3, 1,000 steps, the e12 mission world. Set by hand: the relative frame, the ladder, α, assignment by rank, the sign. Readouts from step 51.

216. **Reinforce gives the curious walker a habit and the Null none.** Under reinforce, the curious walker's repeat share is at least 0.25 and above its own zero walk in each seed. The Null's repeat share is 0.08–0.18 in every condition and seed.
217. **The habit runs forward.** Under reinforce, the curious walker's most-taken slot is forward or ±45° in each seed, and its straightness exceeds both its own zero walk and the reinforce Null in each seed pair. Reason: back and sharp turns lead onto ground it knows.
218. **Diminish pushes the curious walker out.** Under diminish, its near share is below its own zero walk in each seed, and its reach is above its zero walk's in at least 3 of 4. Reason: its nearest offer then points where it rarely goes (back, onto known ground), so it declines it.
219. **The Null is blind to the rule.** Under reinforce and diminish, the Null's near share, repeat share, returns and straightness each fall within the range of its four zero walks, widened by 0.03.
220. **The curious walker crosses the descending track.** In each condition, its track-aligned share is below the Null's in at least 3 of 4 seed pairs. Low confidence: a neighbour across the track is often another pass and date, a neighbour along it the same pass.

*Scored 2026-12-15, 21:40 (`notes/18_direction/report.md`, 4 seeds per condition): 216 partly right (curious reinforce above its zero in 4 of 4, 0.15–0.18 against 0.10–0.15, seed 3 by 0.005; never ≥ 0.25; the Null 0.12–0.15 everywhere); 217 wrong (most-taken slot back in 3 of 4, forward-left in 1; straightness above the reinforce Null 4 of 4, above its zero 2 of 4); 218 wrong (near below its zero 1 of 4, reach above 2 of 4); 219 right; 220 wrong, opposite sign (curious above the Null in 10 of 12 pairs).*

## Experiment 19: the wanderer in the embedding world (added 2026-12-15, 15:00, before the map is built and before any walk in it)

Design: `notes/brief_embedding_navigation.md`. 300k random tiles of the archive (uniform over (cell, date) pairs), no time; a frozen 64-d autoencoder of the glance, trained on the pool, is the map; the radius rule sets an angle between α_min (a real 15 km step) and α_max (a real 2,000 km step); eight offers drawn from the shell at that angle. The current design, curious and Null, seed 0, 1,000 steps. Seen before stating these: two 20-step smoke walks on a test map (2 epochs on the first 5,301 tiles fetched, all from early scenes), which checked the code only. With one seed per condition every comparison below is weaker than a hint.

221. **Geography dissolves.** In both walks the median distance on the planet per step exceeds 1,000 km, and fewer than 5 % of steps stay within 100 km, even at α_min. Reason: the map's look-alikes are spread over the planet, and the pool holds only about 1 % of each place's acquisitions.
222. **The eye's taste survives the change of world.** Chosen minus offered cloud share is negative for the curious walk and within ±0.01 for the Null (steps from 51). Reason: the eye scores what it is shown, wherever the offers come from.
223. **The map has basins of the apparatus.** Each walk's share of quirky tiles taken (fill > 0.5, cloud > 0.5, night or stripe > 0.05) is above the pool's share. In the Null it is at least 1.5 × the pool's. Low confidence. Reason: quirky tiles sit in their own regions of the map, and a walk among look-alikes stays in them once it falls in.
224. **The glance has less to say near home.** In the curious walk, the glance's share of interest at the choice is lower on steps at α_min than on steps at the largest radii (top quarter of α). Reason: offers that are near in the map are glance look-alikes, so the glance novelty separates them less, and the grid and progress decide.
225. **The radius rule still makes places.** Both walks spend at least a third of their steps after the warm-up at α_min, in runs of 5 or more steps. The curious walk's runs are longer than the Null's. Reason: on the planet the rule made places in both walkers, and in the map near offers are alike, so novelty decays in a run as it does on the ground.
226. **Dates scatter.** The median date gap per step exceeds one year in both walks. Night tiles are taken at no more than 3 × their pool share (0.7 %) by the Null. Reason: no time component; a date is a label, and the glance map does not sort by date except through season, sun and the 1977 green band.

Scored 2026-12-16, 09:55 (`notes/19_embed/report.md`; seed 0, one walk per condition, weaker than a hint): 221 right (4,678 and 4,591 km per step; 0.1 % and 0 % within 100 km). 222 wrong (cloud chosen − offered +0.003 in both walks: the walks stay in the map's clear half, where nothing cloudy is offered; the Null part right). 223 wrong, the opposite sign (quirky 0.12 and 0.17 against the pool's 0.49: the map's basins exist, cloud and clear 140° apart, but the walks stay out of the apparatus' half). 224 wrong, the opposite sign (glance share 0.64 at α_min against 0.53 above it; the curious walk has no top quarter of α above α_min, so the 128 steps above α_min stand in). 225 right (0.85 and 0.62 in runs of 5+; curious runs median 18 against 6). 226 right (median date gap 463 and 495 days; Null night 1.45 × the pool's share).

## Experiment 19, seeds 1–3: the seed-0 findings as stated tests (added 2026-12-16, 10:52, after seed 0 and before any walk of seeds 1–3)

Moe, 2026-12-16: run seeds 1–3 for both conditions, same world, map, calibration and configs as seed 0. Seen before stating these: seed 0 of both walks and its report (`notes/19_embed/report.md`). Tested on seeds 1–3 alone (three pairs, new evidence) and reported with seed 0 beside them (four seeds for a lead). Steps 51–999 unless named; definitions as in `analysis/e19_embed/readout.py` and `posthoc.py`.

227. **The walks stay in the dark half.** In every walk of seeds 1–3, both conditions, the quirky share taken is below half the pool's (< 0.25) and the share of tiles more than half cloud is below 0.10. Reason: the map puts cloud, snow and the 1977 band 140° from clear land; the shell reaches 79° at most; the start tile lies in the clear half.
228. **Boredom is the bridge.** In every walk of seeds 1–3 that takes 10 or more tiles more than half cloud, at least 75 % of them are taken on steps above α_min. Reason: from a clear tile the α_min shell is 5 % cloudy.
229. **The curious walker settles.** Its share of steps at α_min and its median run at α_min are both above its Null's in each of seeds 1–3. Reason: seed 0 (0.87 against 0.65; median 18 against 6); near offers in the map stay novel enough to hold the drive.
230. **The glance carries the curious walker's interest.** In each of seeds 1–3, the curious walker's glance share at the choice is above 0.5 and its progress share below 0.10. The Null's glance share is below 0.45. Reason: seed 0 (0.63 / 0.04; Null 0.37).
231. **The curious walker is decisive.** It takes the best offer on more than 40 % of steps in each of seeds 1–3 (the Null about 12.5 %). Reason: seed 0 (0.64).

Scored 2026-12-16, 13:04 (`notes/19_embed/report.md`, "Seeds 1–3"): 227 right (quirky 0.12–0.20, cloud > 0.5 0.001–0.090 in all six walks). 228 wrong (curious seed 2 took 34 cloudy tiles, only 0.26 above α_min: it walked into the bright half at α_min through the 1977 band; the Null's seeds 1 and 2: 0.96 and 1.00). 229 partly right (α_min share 3 of 3; median run 2 of 3, seed 3 3.5 against 7.5). 230 wrong for the curious walker (glance 0.37–0.41, progress 0.21–0.24: seed 0's glance dominance did not recur); the Null part right. 231 right (best offer 0.67–0.71).

## Experiment 19b: the curious wanderer without chance, argmax (added 2026-12-16, 13:10, before the option is built and before any argmax walk)

Moe, 2026-12-16: the curious wanderer always takes the most interesting offer. Everything as e19 curious (`configs/19_embed/e19_curious.yaml`) except the choice: argmax of interest instead of softmax at temperature 0.5. The choice stream is still drawn once per step, so the other streams stay aligned. Seeds 0–3, the same as the softmax walks, so each pair shares its eyes' initialisation and offer stream until the first different choice. Controls: the softmax curious walks and the Null, seeds 0–3 (unchanged). Seen before stating these: all eight e19 walks and their report. Steps 51–999 unless named; readouts as in `analysis/e19_embed/`. Set by hand: the choice rule, a premise ("the eye without chance").

232. **Argmax deepens the band basin.** The 1977 band share is above its softmax pair in at least 3 of 4 seeds, and the argmax walks have more stays of 10+ consecutive band tiles in all (seeds 0–3) than the softmax walks (13). Low confidence: the band basin is post hoc and rests on three seeds. Reason: if the stays are the eye's preference, removing chance should lengthen them; if they are chance, they thin out.
233. **It settles at least as much.** The share of steps at α_min is at least 0.85 in each argmax walk, and at least its softmax pair's in 3 of 4 seeds. Reason: the softmax walker already takes the best offer 64–71 % of the time, and the best offer keeps the drive up.
234. **The dark half still holds.** Tiles more than half cloud are below 0.10 of each argmax walk. Reason: confinement is the map's and the shell's, not the choice's.
235. **Lock-in.** At least one argmax walk has a run of 500 or more steps at α_min (the softmax walks' longest: 329, 713, 308, 408). Reason: without chance, a run ends only when the drive falls.
236. **The apparatus gains.** The quirky share taken (fill > 0.5, cloud > 0.5, night or stripe > 0.05) is above its softmax pair in at least 3 of 4 seeds. Low confidence. Reason: argmax amplifies whatever the eye finds most novel, and in e17 the newborn eye opened on void and glitch.

Scored 2026-12-16, 14:25 (`notes/19_embed/report.md`, "Experiment 19b"): 232 right (band share above its softmax pair in 3 of 4; 18 stays of 10+ against 13). 233 wrong, the opposite sign (α_min share 0.46–0.66, below its softmax pair in 4 of 4: always taking the most novel offer brings the drive down more often). 234 wrong (seed 0 takes 0.55 tiles more than half cloud; seeds 1–3 below 0.10). 235 wrong (longest run 271). 236 right (quirky share above its softmax pair in 4 of 4: 0.64 / 0.22 / 0.35 / 0.21).
