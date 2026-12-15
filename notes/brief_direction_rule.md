# Brief: experiment 18, radius by direction (reinforce and diminish)

Moe, 2026-12-14: a radius rule set by the walker's own history of directions, in two signs. Directions are relative to the walker's heading. Predictions 216–220: `notes/06_characters/expectations.md`.

## The rule

- **Frame.** Slot k = 0…7 lies at bearing heading + 45° · k (0 forward, 2 right, 4 back, 6 left). Heading = the bearing of arrival of the last move: the great-circle bearing at the current cell, pointing away from the previous cell. (Today's `compass_frame: heading` uses the initial bearing at the previous cell. Change this only under the new mode.)
- **Distances.** The e14 ladder: eight radii log-spaced from 15 to 2,000 km (15, 30, 60, 120, 245, 490, 990, 2,000 km). Each step offers each radius once. Only their assignment to slots changes.
- **Habit.** p_k starts at 1/8. After a move into slot c: p ← (1 − α) · p + α · e_c, with α = 0.05 (about 20 moves of memory).
- **Assignment.** Slots are ranked by p, with ties in random order (stream `mix`, which also draws the zero order, as in e14).
  - `direction_gain: +1` (reinforce): the highest p gets 15 km, the next 30 km, …, the lowest 2,000 km.
  - `direction_gain: -1` (diminish): the reverse.
  - `direction_gain: 0` (zero): a fresh random permutation each step. This is e14 in the heading frame, the reference for both signs.
- **Warm-up.** As in e14: steps 1–50 at r_min on every slot. p updates from step 1, and the assignment starts at step 51.
- **Edge cases.**
  - A move made after the compass was turned (every target dropped) or by the nearest-cells fallback does not update p.
  - An offer dropped on its own (no cell within snap tolerance, or an exhausted stack) leaves its slot empty and leaves the ranks unchanged.
- **Choice.** Curious: softmax over interest, T = 0.5. Null: uniform. The drive is logged and steers nothing.

## Walks

- `radius_mode: direction`, `compass_frame: heading`, `direction_gain` ∈ {+1, −1, 0} × {curious, Null}, seeds 0–3: 24 walks.
- Everything else as e14: the e12 mission world (`stack: revisit_next`), born on 479U_839L, 1,000 steps, two eyes top-4. No clock and no time offer.
- Each walk is reported with the acquisition date of its last tile next to its step count.

## Set by hand and to emerge

- **Set by hand:** the relative frame, the ladder, α, assignment by rank, the sign of the gain.
- **To emerge:** everything below.

## Readouts (steps 51–1,000)

1. **Near share:** moves to one of the two nearest offers.
2. **Repeat share:** moves into the same slot as the previous move. Also the share of moves per slot.
3. **Straightness:** net displacement / path length over windows of 20 moves (median).
4. **Returns:** moves onto a cell visited before.
5. **Places** (runs of at least 5 moves of 30 km or less), reach (max km from start), unique cells: as in e14.
6. **Track alignment:** among moves of 30–990 km, the share whose bearing lies within 22.5° of the local descending-track axis, in either direction (chance 0.25). The local axis is the bearing between consecutive rows' median scene centres on the nearest WRS-1 path (`data/landsat1/scenes.parquet`, day scenes).

## Code

- `agent/compass.py`: the habit vector and the assignment by rank.
- `agent/walk.py`:
  - `radius_mode: direction` with `direction_gain` and `direction_alpha`;
  - the arrival bearing under this mode;
  - p in the checkpoint;
  - per step, the log carries p (8 values), the radius of each slot and the slot chosen.
- `configs/18_direction/`, batch script `scripts/hikes_e18.sh`, and a git tag before the first walk.
- Runs on the Mac. Check free disk space first; the tile cache is capped at 25 GB.
