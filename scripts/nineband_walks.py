"""Runs the nine-band walks unattended, on Windows or the Mac (notes/brief_nineband_build.md, D3.2 for the walks).

    python scripts/nineband_walks.py run geo_curious:0 geo_null:0 geo_curious:1 geo_null:1 --parallel 2
    python scripts/nineband_walks.py run thread_curious:0 thread_null:0 --phase smoke --steps 300
    python scripts/nineband_walks.py status
    (touch runs/<phase>/HALT to stop starting new walks and to stop the running ones at their next checkpoint-free moment: they are
     killed and resume from their last checkpoint when run again)

- Each walk is `python -m agent.walk9 configs/nineband/<cond>.yaml --walk K --resume`: it continues from its resume.pt, or starts.
  A walk with walk.json is done and is skipped. A walk that exits with an error is started again (it resumes) up to --retries times.
- Before each start: free disk space on the runs disk and on the tile cache's disk must be at least --min-free-runs-gb and
  --min-free-cache-gb; otherwise the runner waits (and says so once).
- One log per walk: logs/nineband/<phase>_<cond>_w<K>.log. Runner events: runs/<phase>/runner.log.
The machine is chosen per walk by agent/walk9.pick_device (CUDA, else MPS, else CPU). Bandwidth is shared: walks running side by side
each fetch more slowly; the geographic walks are bandwidth-bound, the thread walks read the pre-downloaded pool from disk.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def free_gb(p: Path) -> float:
    p = Path(p)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def log(phase_dir: Path, msg: str) -> None:
    phase_dir.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(phase_dir / "runner.log", "a") as f:
        f.write(line + "\n")


def run(walks: list[str], phase: str, parallel: int, retries: int, min_free: tuple[float, float], steps: int | None, sets: list[str]) -> None:
    from data.s2l1c_store import cache_root

    pd_ = ROOT / "runs" / phase
    halt = pd_ / "HALT"
    queue = [(w.split(":")[0], int(w.split(":")[1])) for w in walks]
    tries = {q: 0 for q in queue}
    running: dict[tuple, tuple[subprocess.Popen, object]] = {}
    cache = cache_root({})
    log(pd_, f"runner start: {walks}, parallel {parallel}, cache {cache}")
    waiting = False
    while queue or running:
        if halt.exists():
            for q, (p, fh) in running.items():
                p.kill()
                fh.close()
                log(pd_, f"HALT: killed {q} (it resumes from its last checkpoint)")
            log(pd_, "HALT: runner exits")
            return
        for q, (p, fh) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[q]
            done = (pd_ / q[0] / f"w{q[1]:03d}" / "walk.json").exists()
            if rc == 0 and done:
                log(pd_, f"{q[0]} w{q[1]:03d} done")
            elif rc == 0:
                log(pd_, f"{q[0]} w{q[1]:03d} exited 0 without walk.json (stopped early?)")
            else:
                tries[q] += 1
                if tries[q] <= retries:
                    log(pd_, f"{q[0]} w{q[1]:03d} exit {rc}: restart {tries[q]}/{retries} (resumes)")
                    queue.insert(0, q)
                else:
                    log(pd_, f"{q[0]} w{q[1]:03d} exit {rc}: gave up after {retries} restarts")
        while queue and len(running) < parallel:
            q = queue.pop(0)
            if (pd_ / q[0] / f"w{q[1]:03d}" / "walk.json").exists():
                log(pd_, f"{q[0]} w{q[1]:03d} already done: skipped")
                continue
            f1, f2 = free_gb(pd_), free_gb(cache)
            if f1 < min_free[0] or f2 < min_free[1]:
                if not waiting:  # logged once per wait
                    log(pd_, f"disk below the minimum (runs {f1:.0f} of {min_free[0]:.0f} GB, cache {f2:.0f} of {min_free[1]:.0f} GB): {q} not started; runner waits")
                waiting = True
                queue.insert(0, q)
                break
            waiting = False
            lp = ROOT / "logs" / "nineband" / f"{phase}_{q[0]}_w{q[1]:03d}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "agent.walk9", str(ROOT / "configs" / "nineband" / f"{q[0]}.yaml"), "--walk", str(q[1]), "--phase", phase, "--resume"]
            if steps:
                cmd += ["--steps", str(steps)]
            if sets:
                cmd += ["--set", *sets]
            fh = open(lp, "ab")
            flags = (0x00000200 | 0x08000000) if os.name == "nt" else 0  # Windows: CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
            running[q] = (subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags), fh)
            log(pd_, f"{q[0]} w{q[1]:03d} started (pid {running[q][0].pid}), free GB runs {f1:.0f} cache {f2:.0f}")
        time.sleep(5)
    log(pd_, "runner: queue empty")


def status(phase: str) -> None:
    pd_ = ROOT / "runs" / phase
    for d in sorted(pd_.glob("*/w*")):
        w = d / "walk.json"
        if w.exists():
            j = json.loads(w.read_text())
            print(f"{d.parent.name}/{d.name}: done, {j['steps']} steps, {j['unique_tiles']} tiles, {j['seconds'] / 3600:.1f} h")
        elif (d / "resume.pt").exists():
            parts = sorted((d / "parts").glob("steps_*.parquet"))
            print(f"{d.parent.name}/{d.name}: running or stopped; last checkpoint chunk {len(parts)}")
        else:
            print(f"{d.parent.name}/{d.name}: started, no checkpoint yet")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("walks", nargs="+", help="<condition>:<walk>, e.g. geo_curious:0")
    r.add_argument("--phase", default="nineband")
    r.add_argument("--parallel", type=int, default=2)
    r.add_argument("--retries", type=int, default=20)
    r.add_argument("--min-free-runs-gb", type=float, default=5.0, help="free space needed on the runs disk (a walk writes < 1 GB)")
    r.add_argument("--min-free-cache-gb", type=float, default=30.0, help="free space needed on the tile cache's disk")
    r.add_argument("--steps", type=int)
    r.add_argument("--set", nargs="*", default=[])
    s = sub.add_parser("status")
    s.add_argument("--phase", default="nineband")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.walks, a.phase, a.parallel, a.retries, (a.min_free_runs_gb, a.min_free_cache_gb), a.steps, a.set)
    else:
        status(a.phase)


if __name__ == "__main__":
    main()
