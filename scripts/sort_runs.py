"""Sort runs/ by world: runs/landsat1/ (the Landsat 1 MSS mission and the single-pass world of experiments 10 and 12) and
runs/sentinel2/ (the Major TOM Sentinel-2 work, h2910 to e09, and the nine-band walks of the sentinel-9band branch).

    python scripts/sort_runs.py            # dry run: prints every move, moves nothing
    python scripts/sort_runs.py --apply    # moves (same disk: a rename, no copy)

The world of a run is read from its config.yaml (world: landsat1 | landsat_pass -> landsat1; any other world, or none, ->
sentinel2). Entries without a config (logs, films, GAN folders, phase folders) are sorted by name (RULES). A phase folder whose
walks come from both worlds (runs/smoke: the Landsat 1 smoke walks of 2026-11-12 and the nine-band smoke walks of 2026-12-09)
is split condition by condition. Anything it cannot place is left where it is and listed. Safe to run again: the two world
folders are skipped, and nothing is ever overwritten.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
WORLDS = ("landsat1", "sentinel2")

# by name, for entries without a config.yaml (first match wins)
RULES = [
    (r"^(g\d+|gen1|upscaler|dryrun.*|long.*|test|gan_imgs_temp)$", "landsat1"),  # brief v2: the walks, the recursion G1-G5, the upscaler
    (r"^(e10|e12)_.*$", "landsat1"),                                                # one Landsat 1 pass (e10, e12) and the mission (e12_l1)
    (r"^(gen1_batch\..*|.*_cache_cap\.log|hikes_e12\..*|e12_batch\..*|smoke_.*\.log)$", "landsat1"),
    (r"^(h2910|h0111|e08|e09|global|confined|baseline|ddpm|stills|dreams|v3|nineband|pilot).*$", "sentinel2"),
    (r"^(hikes_.*|e0[89]_.*batch\..*|h0111_batch\..*)$", "sentinel2"),
]


def world_of_config(d: Path) -> str | None:
    """The world of the first config.yaml in d (up to three levels down), or None if d holds none."""
    cfgs = sorted(d.glob("config.yaml")) + sorted(d.glob("*/config.yaml")) + sorted(d.glob("*/*/config.yaml"))
    if not cfgs:
        return None
    for line in cfgs[0].read_text().splitlines():
        if line.startswith("world:"):
            return "landsat1" if line.split(":", 1)[1].strip() in ("landsat1", "landsat_pass") else "sentinel2"
    return "sentinel2"  # no world key: the regional default of agent/walk.py, or a nine-band config (agent/walk9.py)


def world_of_name(name: str) -> str | None:
    return next((w for pat, w in RULES if re.match(pat, name)), None)


def mixed(d: Path) -> bool:
    """A phase folder whose conditions come from both worlds."""
    ws = {world_of_config(c) for c in d.iterdir() if c.is_dir()} - {None}
    return len(ws) > 1


def plan() -> tuple[list[tuple[Path, Path]], list[Path]]:
    moves, left = [], []
    for e in sorted(RUNS.iterdir()):
        if e.name in WORLDS or e.name == ".DS_Store":
            continue
        if e.is_dir() and mixed(e):
            for c in sorted(e.iterdir()):
                if c.name == ".DS_Store":
                    continue
                w = (world_of_config(c) if c.is_dir() else None) or ("sentinel2" if c.name == "runner.log" else None)  # runner.log: scripts/nineband_walks.py
                (moves.append((c, RUNS / w / e.name / c.name)) if w else left.append(c))
            continue
        w = (world_of_config(e) if e.is_dir() else None) or world_of_name(e.name)
        (moves.append((e, RUNS / w / e.name)) if w else left.append(e))
    return moves, left


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    moves, left = plan()
    clash = [d for _, d in moves if d.exists()]
    assert not clash, f"already there, nothing moved: {clash}"
    for s, d in moves:
        print(f"{'mv' if a.apply else 'would mv'} {s.relative_to(RUNS)} -> {d.relative_to(RUNS)}")
        if a.apply:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
    for e in {s.parent for s, _ in moves if s.parent != RUNS} if a.apply else ():
        if not [f for f in e.iterdir() if f.name != ".DS_Store"]:  # a split phase folder, now empty
            shutil.rmtree(e)
    for e in left:
        print(f"left in place (no world found): {e.relative_to(RUNS)}")
    print(f"{len(moves)} {'moved' if a.apply else 'to move'}, {len(left)} left")


if __name__ == "__main__":
    main()
