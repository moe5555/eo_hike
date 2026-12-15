# Brief: Embedding-based Navigation

As a contrast to the cartesian, latitude and longitude compass, we explore an embedding-based compass. We train an embedding on Landsat-1 data and allow the walker to navigate through the dataset via its embedding. The offers presented to the walker are based on proximity and distance within the embedding, not based on the proximity/distance on Earth.

## Experiment 19: the spec (Moe's decisions of 2026-12-15)

Prototype on the Mac, data on Touro (`/Volumes/Touro/MASat/embed/`). Code: `data/landsat1_embed.py` (the world and the map), `agent/embed_walk.py` (the walk), `configs/19_embed/`, `scripts/e19_run.sh`.

### The world
- **About 300k random tiles**: 300,000 (cell, date) pairs drawn uniformly over the clock world's 31.8 M acquisitions (one product per date), seed 20261215, plus the start tile. This is 222k cells and 112k scenes. Sampling over pairs keeps the archive's own weighting: cells imaged often and the early mission are over-represented, as they are in the archive.
- **No time component**: a tile is a point, and its date is only a label. There is no clock, no time offer and no end by dates.
- Tiles are read into the Landsat 1 clock store's cache on Touro (about 255 KB each, about 75 GB in all; about 10 tiles/s). Quirks are measured as always and never shown to the walker.

### The map (set by hand)
- **Trained on Landsat 1 itself**: the eyes' autoencoder (`agent/model.py`, 64-d latent) on the **glance** of every pool tile (the whole tile at 32 px, about 333 m/px, as the walker's glance eye sees it). MSE, Adam 1e-3, batch 256, 20 epochs, seed 20261215, 2 % held out for the loss curve. Trained once, then frozen.
- Each tile's map vector is its encoder latent, L2-normalised. Distances are angles on the unit sphere, as novelty sees unit latents.
- The map is not the walker's: it does not learn during a walk, and the walker's two eyes are grown from random weights as always.
- Premises named here: the glance as the map's view, the architecture, the training length and the normalisation. A different map is a different world.

### The horizon
- **The radius rule is unchanged.** The drive sets r between r_min = 15 km and r_max = 2,000 km (`agent/compass.radius`, warm-up 50 steps at r_min).
- **r becomes an angle** α, log-linearly between α_min and α_max, as in the GAN latent walks:
  - α_min is the map's median angle between pool tiles 15 km ± 25 % apart in the same scene (same pass and date), because a sideways step on the planet shows its neighbour at the clock's date;
  - α_max is the median angle between pool tiles 2,000 km ± 25 % apart acquired within 9 days of each other (the planet's far step under the clock).
- **Eight offers.** The map is discrete and has no bearings, so the offers are 8 tiles drawn at random from the **shell** at α ± 25 % (the planet's snap tolerance). If the shell holds fewer than 8, it is topped up by the tiles closest to it in log angle, and `n_shell` is logged. The current tile is never offered; tiles visited before may be.
- `calibration.json` also records the map's nearest-neighbour angles, the angles of random pairs and the shell sizes at α_min and α_max, so the shell rule can be read against the map's grain.

### The walker and the control
- The current design (`configs/12_two_eye/e12_l1_two_top4.yaml`): two eyes, top-4, w_glance 1, the drive on interest_long, temperature 0.5. The Null (`e12_l1_null.yaml`) chooses uniformly among the same offers; its radius follows its own drive.
- Born on 479U_839L at its first acquisition (1972-07-25), as every walk.
- **First round:** 1,000 steps, seed 0, curious and Null (Moe: one seed per condition first). One seed is not even a hint (four seeds for a lead).

### Readouts
- **Geography from outside:** km per step (the map's neighbours on the planet), the share of steps within 100 km, the 30° boxes reached, dates and night.
- **The eye's taste against the Null:** chosen minus offered cloud, fill, stripe and night.
- **The radius rule in the map:** the share of steps at α_min, the length of runs at α_min ("places" in the map), and `n_shell`.
- **Interest decomposition at the choice**, split by α_min and α_max steps.
- **Quirk share of the walk** against the pool's.

### Not in this round
- More seeds, longer walks, a map from the walker's own eyes, a foundation-model map, a 2-D projection for the film. A UMAP would be display only and never the walker's ground.
