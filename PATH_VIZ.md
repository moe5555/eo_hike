# Landsat 1 walk viewers

The HTML viewers of the Landsat 1 walks on the Mac, as of 2026-12-09. Each viewer lives in its run folder under `runs/landsat1/` (git-ignored) with its tiles beside it, so it opens from where it is, nothing copied. The generation-1 walks and the latent walks are on the PC and have no viewer here.

Every viewer has a **montage** card below the filmstrip (rebuilt 2026-12-10): the image sequence, full screen if wished, each image held for a time set by a value you choose (appetite, novelty, progress, drive, distance, quirks, ...), on a uniform or accelerating log clock. Settings carry over between viewers; "timing CSV" saves the timing to render a film from.

Open one in the browser, not the editor: `open <path>` in a terminal, or right-click → Reveal in Finder and double-click it.

| Viewer | World | Walker | Steps | Unique tiles | Clock | Built |
|---|---|---|---:|---:|---|---|
| [dry run, curious w002](runs/landsat1/dryrun/curious/w002/viewer/index.html) | mission (clock world, v2) | curious, q = 1 (dry run) | 3,000 | 2,352 | 1972-08-02 → 1977-10-03, ended by the step cap | 2026-11-13 |
| [e14_l1_two_top4_mixed_space_s0](runs/landsat1/e14_l1_two_top4_mixed_space_s0/viewer/index.html) | mission (revisit rule) | the same walk as e14 curious s0, re-run with the memory-space card | 1,000 | 953 | — | 2026-12-10 |
| [e14_l1_two_top4_mixed_s0](runs/landsat1/e14_l1_two_top4_mixed_s0/viewer/index.html) | mission (revisit rule) | two eyes, top-4, mixed-distance offers (e14) | 1,000 | 953 | — | 2026-12-10 |
| [e14_l1_null_mixed_s0](runs/landsat1/e14_l1_null_mixed_s0/viewer/index.html) | mission (revisit rule) | Null, mixed-distance offers (e14) | 1,000 | 980 | — | 2026-12-10 |
| [e12_l1_two_top4_s0](runs/landsat1/e12_l1_two_top4_s0/viewer/index.html) | mission (revisit rule) | two eyes, top-4 | 1,000 | 709 | — | 2026-11-12 |
| [e12_l1_two_top4_s1](runs/landsat1/e12_l1_two_top4_s1/viewer/index.html) | mission (revisit rule) | two eyes, top-4 | 1,000 | 603 | — | 2026-11-12 |
| [e12_two_top4_s0](runs/landsat1/e12_two_top4_s0/viewer/index.html) | one pass (LM01_183, 1972-11-22) | two eyes, top-4 | 1,000 | 665 | — | 2026-11-12 |
| [e12_null_s0](runs/landsat1/e12_null_s0/viewer/index.html) | one pass (LM01_183, 1972-11-22) | Null | 1,000 | 630 | — | 2026-11-12 |

```sh
open runs/landsat1/dryrun/curious/w002/viewer/index.html
open runs/landsat1/e14_l1_two_top4_mixed_space_s0/viewer/index.html
open runs/landsat1/e14_l1_two_top4_mixed_s0/viewer/index.html
open runs/landsat1/e14_l1_null_mixed_s0/viewer/index.html
open runs/landsat1/e12_l1_two_top4_s0/viewer/index.html
open runs/landsat1/e12_l1_two_top4_s1/viewer/index.html
open runs/landsat1/e12_two_top4_s0/viewer/index.html
open runs/landsat1/e12_null_s0/viewer/index.html
```

To build a viewer for another Landsat 1 walk (it goes to `<run>/viewer/`):

```sh
.venv/bin/python analysis/e12/walk_viewer.py runs/landsat1/<run>     # e.g. runs/landsat1/e12_l1_null_s0, runs/landsat1/long/curious/w011
```
