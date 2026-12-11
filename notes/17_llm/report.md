# Experiment 17: an LLM names the place, the wanderer chooses the image — report (2026-12-11)

Decision: Moe, 2026-12-11 (`notes/brief_landsat_llm.md`; the decisions in conversation are recorded in `notes/06_characters/expectations.md`, before 195, 202, 207 and 211). Code: `agent/llm_walk.py`, `configs/17_llm/`, queues `scripts/e17_run.sh` and `scripts/e17_null_run.sh`. Readouts: `analysis/e17/sheets.py` (contact sheets), `analysis/e17/compare.py` (the table below, saved in `results/walks.txt`). Tags: `e17-llm`, `e17-vlm`, `e17-world`, `e17-null` (`1577b14`). Every walk ran from `e17-null` or earlier. Predictions 195–215 were dated before the walks they bear on.

**What the experiment became.** It began as a comparison of LLM personas (curator, geographer, media archaeologist, against a neutral prompt and a random area picker). Moe redirected it twice:
- First, toward an LLM that sees the images ("let the model see": Gemma 3 4B replaced Mistral 7B) and wants to cover the planet (the world task).
- Then away from the LLM altogether: "use the Gemma as the same and then do a null versus curious wanderer comparison… We're interested in the algorithmic search, less the LLM-powered part of it."

The main result is therefore the **curious-against-Null comparison** in the world task, 4 seeds per condition. The persona walks were not run beyond the curator's and one neutral seed; they are records, not results.

**The world and the walk.**
- The world is the e12 mission world (`stack: revisit_next`: a revisit shows the cell's next acquisition; there is no clock and no time offer). Every walk is born on 479U_839L (South Dakota, 1972-07-25) and takes 50 steps.
- **Each step:**
  - Gemma 3 4B, under the curator prompt, sees two images: the last 9 tiles the wanderer kept, and a map of the archive with its earlier areas.
  - It names a place and its centre.
  - Up to 1,000 cells are drawn uniformly within 300 km of that centre.
  - The e14 eyes (glance plus grid with top-4 pooling, plus learning progress) score every offer.
  - The **curious** wanderer takes the most interesting offer (argmax). The **Null** takes one at random, using the RNG stream `choice`.
  - Both wanderers' eyes train on what they took and remember it. Gemma is told the area's mean interest under the wanderer's own eyes.
- The prompt is word for word the same for both conditions, including "keeps the one most novel to it". Gemma does not know which wanderer it steers.
- **Dates.** No clock. The tiles taken are dated 1972-07 to 1976-03, almost all 1972–73: the first acquisitions of each cell come first.
- **Gemma is not reproducible under Ollama on the Mac.** With the same prompt and seed, the first area differed. The seeds fix the wanderer, not the LLM, so paths differ partly because Gemma does.

**Set by hand** (premises): Gemma 3 4B and its temperature (0.7); the curator prompt and the world task (cover the planet, go somewhere new, "low novelty means… go somewhere very different"); the map and the sheet of 9 images; the 300 km area; 1,000 offers; 50 steps; argmax for the curious wanderer, a uniform choice for the Null; the feedback (mean area interest).
**Emerged:** what each wanderer took within an area; where Gemma sent it, given what it had kept and how novel it found it.

## Short version

- **The curious eye picks the picture and the Null takes what the place gives.**
  - **The curious walks** open on void and glitch: black, flat grey, white, red scan-line panels, black-and-white bars.
  - They then settle into clear ground:
    - red forest and river meanders in the Amazon and Congo;
    - mountain relief in Tibet and Greenland;
    - long sea-ice sequences in the Ross Sea (seeds 0 and 3), floes on black water.
  - **The Null walks** keep cloud, haze and flat fields. Their strongest runs are the apparatus where it is the place itself:
    - seed 0's Falklands, scan lines over cloud;
    - seed 3's last 14 steps on the Antarctic ice, pastel pink and yellow stripes over white, every one a random pick among the area's offers.
- **The cloud gap is the curious wanderer's, in four of four seeds (a lead).**
  - From step 11, taken-minus-offered cloud share is −0.10 to −0.24 for the curious wanderer, against −0.05 to +0.04 for the Null.
  - Quirky tiles (fill, cloud > 0.5 or night) are 0.10–0.18 of what it takes against 0.27–0.35 offered. The Null takes them at the rate offered (0.22–0.44 against 0.24–0.45).
- **The opening of void and glitch is the curious eye's:** 3–6 quirky tiles in its first 10 steps against 1–4 for the Null. The Null had fewer in 3 of 4 seed pairs and the same number in one.
- **Stripes lean curious, but less firmly.** Taken-minus-offered stripe share is +0.14 to +0.30 in 3 of 4 curious seeds (−0.12 in seed 0), against +0.03 to +0.09 for the Null. A hint, not a lead.
- **Where the walks go is Gemma's.**
  - Both conditions get the same canon of places: Montana, Iceland, Greenland, Amazon, Congo, Sahara, Namibia, Atacama, Patagonia, Tibet, Gobi, Antarctica.
  - Both get the same pattern: a wide opening tour, then stays of 5–9 steps in a few of them.
  - Both reach 14–17 boxes of 30° by 30°.
- **The curious eye may lengthen the stays through Gemma: a hint, not a lead.**
  - The longest stay is 8–21 steps for curious against 5–9 for the Null.
  - The share of steps within 600 km of the last area is 0.57–0.59 against 0.51–0.57.
  - Steps south of 60° S: 6–24 against 0–16.
  - The ranges overlap, and Gemma's own randomness is in every number.
- **Predictions:**
  - 211 wrong by the letter (3 of 4 pairs; one tie);
  - 212 wrong by the letter (curious seed 2 at −0.0998 against the −0.10 line; all four curious below every Null);
  - 213 wrong (two Null walks below the curious range);
  - 214 wrong (2 of 4 Null walks reached 8 Antarctic steps);
  - 215 wrong (2 of 4);
  - 207 right for seeds 2–3; 210 right for cloud in 4 of 4, stripes in 3 of 4.

## Tables

### Per walk (50 steps; "taken − offered" from step 11)

| walker | seed | quirky in steps 1–10 | quirky taken / offered | cloud taken − offered | stripe taken − offered | next area ≤ 600 km | longest stay (steps) | median jump (km) | steps < 60° S | 30° boxes | area novelty, steps 41–50 minus 1–10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| curious | 0 | 6 | 0.18 / 0.35 | −0.24 | −0.12 | 0.59 | 10 | 183 | 11 | 19 | −3.74 |
| curious | 1 | 4 | 0.10 / 0.35 | −0.24 | +0.30 | 0.57 | 21 | 291 | 24 | 14 | −2.97 |
| curious | 2 | 3 | 0.12 / 0.27 | −0.10 | +0.14 | 0.59 | 8 | 242 | 6 | 14 | −3.02 |
| curious | 3 | 4 | 0.10 / 0.31 | −0.17 | +0.24 | 0.57 | 11 | 258 | 13 | 17 | −2.67 |
| Null | 0 | 3 | 0.40 / 0.38 | −0.01 | +0.04 | 0.57 | 9 | 298 | 7 | 16 | −3.33 |
| Null | 1 | 2 | 0.26 / 0.24 | +0.04 | +0.09 | 0.51 | 5 | 277 | 0 | 14 | −4.00 |
| Null | 2 | 1 | 0.22 / 0.28 | −0.05 | +0.03 | 0.51 | 8 | 281 | 8 | 15 | −2.22 |
| Null | 3 | 4 | 0.44 / 0.45 | −0.03 | +0.04 | 0.57 | 9 | 216 | 16 | 16 | −5.66 |
| *neutral prompt, curious* | 0 | 2 | 0.12 / 0.29 | −0.11 | +0.21 | 0.31 | 3 | 5,153 | 2 | 15 | −2.76 |

Definitions:
- **Quirky:** fill > 0.5, cloud > 0.5 or a night pass.
- **Striped:** stripe > 0.05 in any band.
- **Stays and jumps** are measured between consecutive area centres (Gemma's choices), not between tiles.
- **Area novelty** is the mean interest over the area's offers, under the walker's own eyes (z-scored within each batch).
- The Null's taken offer had a median rank in interest of 299–646 of 1,000; the curious wanderer's is 1 by construction.

### Contact sheets (the artistic record)

| | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| curious | `runs/landsat1/e17_world_curator_s0/taken.jpg` | `…_s1/taken.jpg` | `…_s2/taken.jpg` | `…_s3/taken.jpg` |
| Null | `runs/landsat1/e17_world_null_curator_s0/taken.jpg` | `…_s1/taken.jpg` | `…_s2/taken.jpg` | `…_s3/taken.jpg` |

Each run folder also holds `offers_step01.jpg` (all 1,000 offers of step 1, the taken one outlined), `areas.png`, the map Gemma saw at each step (`seen/map_XX.jpg`), and the sheet it saw (`seen/step_XX.jpg`).

### Places Gemma named (consecutive repeats collapsed)

- **Curious 2:** Montana, Iceland, off Greenland, southern Chile, Western Australia, eastern Siberia ×2, Amazon, southern Africa, Sahara, Tibet, Gobi ×4, Antarctic Peninsula, eastern Greenland ×8, Amazon ×5, Congo ×3, Sahara ×2, Antarctica ×6, Patagonia ×3, Amazon ×7.
- **Null 3:** Montana, Yukon, Iceland, Amazon, Sahara, Namibia, Ross Ice Shelf, East Greenland ice cap, Siberia, Mongolia, Gobi, Namibia, Patagonia ×2, Sahara, Amazon ×3, Congo ×9, Tibet ×3, northern Australia, Sahara, Atacama, Patagonian ice fields ×2, Antarctica ×5, East Antarctica ×2, Weddell Sea ×8.

The other six walks read the same way. Every walk opens with one place per step across the atlas, then stays in a few.

## Findings

1. **Within a place, the curious eye chooses clear ground over cloud; the Null does not (a lead, 4 of 4).**
   - Curious taken-minus-offered cloud is −0.10 to −0.24; the Null's is −0.05 to +0.04. All four curious walks fall below every Null walk.
   - This is the same taste the eyes show in every other world (the generation-1 walks, e14) and with Mistral (blind). It survives an LLM choosing the areas and 1,000 offers a step.
   - Set by hand: argmax over 1,000 offers, the eyes. Emerged: that the most interesting tile is rarely a cloudy one.
   - *RQ2, chapters 6–7: what the eyes attend to, against a Null matched area for area.*

2. **The opening of void and glitch is the curious eye's, while it is newborn (3 of 4 pairs; one tie).**
   - In steps 1–10 the curious wanderer takes 3–6 quirky tiles, the Null 1–4: black, flat fill, white, scan-line panels.
   - An untrained autoencoder finds the poles of the archive most novel. Once it has seen them, they stop being novel.
   - This is the e17 blind curator's opening again: the first black tiles there came from learning progress (z 2.6).
   - *RQ2, chapters 6–7: the eye's idiosyncrasy in its first steps.*

3. **The apparatus in a collection can be the place's, not the eye's (by eye, then by number).**
   - The Null's most striking sequences are scan lines over cloud in the Falklands (seed 0) and pastel striping over Antarctic ice (seed 3, steps 37–50). Each is a random pick among 1,000 offers, so the area was striped through and through.
   - Gemma chose those places; the archive's coverage there is the instrument's.
   - Across walks, the Null's taken-minus-offered stripe share is +0.03 to +0.09 (no taste).
   - The curious wanderer's is +0.14 to +0.30 in 3 of 4, a hint that it takes stripes even where they are not the whole area.
   - *RQ2, chapters 5 and 8: data and phenomenon coming apart, by place.*

4. **Where the walks go is Gemma's, and the canon is the same for both wanderers.**
   - Both conditions name the same dozen famous landscapes, open with a tour of one place per step, and settle into stays.
   - The Null reaches as many 30° boxes as the curious wanderer (14–16 against 14–19).
   - **The prompt, not the wanderer, makes it dwell.** The one neutral-prompt walk, which is curious, jumped a median 5,153 km with no stay longer than 3. The persona, not the eye, is the main source of dwelling (one seed, a hint).
   - Set by hand: the prompt and the map. Emerged: Gemma's canon, the same under both wanderers.
   - *RQ1, chapter 2: an itinerary set by an atlas-like imagination; and the delegation of "where" to a language model.*

5. **The loop through Gemma may carry the eye into the path a little (a hint).**
   - The curious walks stay longer in one place (longest stays of 8–21 against 5–9 steps).
   - They return to near areas slightly more (0.57–0.59 against 0.51–0.57).
   - Gemma sees the kept images and hears the novelty, so a wanderer that keeps clear, striking tiles may hold it longer.
   - The ranges overlap, and Gemma is not reproducible, so this is not a lead.
   - The novelty Gemma hears does not separate the conditions (finding 6).
   - *RQ2, chapter 7: whether the eye's taste reaches the itinerary when another agent picks the places.*

6. **Negative: the novelty feedback does not mark the curious wanderer.**
   - Area novelty falls over the walk in every walk, by −2.2 to −5.7 SD, with no ordering between conditions (215 wrong, 2 of 4).
   - Each walker's memory fills with what it took, and offers are z-scored within the step, so the mean falls for both.
   - *RQ2: a readout that does not discriminate; dropped.*

## Against the predictions

| # | prediction | result | why |
|---|---|---|---|
| 211 | ≥ 3 quirky in steps 1–10 per curious walk; each Null fewer than its seed's curious | **wrong by the letter** (curious 6/4/3/4 all ≥ 3; Null fewer in 3 of 4 pairs, equal in seed 3) | the direction holds; the Null's seed 3 drew a quirky opening by chance (0.45 of its offers were quirky) |
| 212 | curious cloud gap < −0.10, Null within ±0.05 | **wrong by the letter** (curious seed 2 at −0.0998; Null all within ±0.05) | the separation is clean (finding 1); the threshold was set from two seeds |
| 213 | the Null dwells as the curious wanderer does | **wrong** (Null 1 and 2 below the curious 600 km share; Null 1's longest stay 5 against 8–21) | the low-confidence clause: the loop may carry the eye into the path (finding 5) |
| 214 | each Null ≥ 8 steps south of 60° S | **wrong** (7, 0, 8, 16) | Antarctica is in the canon of both (finding 4), but how long a walk stays there varies with Gemma's draw |
| 215 | the Null's novelty falls less | **wrong** (2 of 4) | both memories fill; the readout does not discriminate (finding 6) |
| 207 | ≥ 12 boxes of 30° per walk | **right** for seeds 2–3 and all Null walks (14–19) | |
| 210 | curious cloud gap negative and stripe gap positive after step 10 | **right for cloud** (4 of 4), **stripes 3 of 4** (seed 0 negative) | |

Not tested: 195–206 (persona comparison, blind and seeing), except as records.
- 195 is wrong for every walk that ran. The curious wanderer takes fewer quirky tiles than offered: 0.40 against 0.53 for the blind Mistral curator, 0.10–0.18 against 0.27–0.35 here. The smoke walk's full-fill choices were the newborn eye's (finding 2).
- 208 (the canon) was scored wrong on seeds 0–1 (7 shared names, against the 10 predicted), but the canon is visible across all eight walks.

## For review

- **Is this a premise worth keeping?** An LLM chooses the place and the wanderer chooses the image. In this design the curious eye's taste is clean against an area-matched Null.
  - It gives an artistically legible collection: a tour of the atlas's landscapes, shot clear.
  - But "where" is no longer the wanderer's. Its walk is an itinerary set by Gemma's canon.
  - Whether that suits the thesis (wayfaring delegated to a language model's atlas) is your call.
- **Gemma's non-reproducibility.** Ollama on the Mac does not repeat a reply under a fixed seed. If this design continues, the LLM's replies could be logged and replayed. A replayed Gemma would make the Null see the same places as the curious wanderer, isolating the eye completely; it would lose the loop (finding 5).
- **The Null's most "artistic" sheets are the apparatus by place** (finding 3). If the film uses these collections, the Null's Antarctic stripes and the curious wanderer's Ross Sea floes are the two poles.
- Not done: the persona comparison (dropped by Moe), the random area picker, more steps.
