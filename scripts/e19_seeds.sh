#!/usr/bin/env bash
# Experiment 19, seeds 1-3 (Moe 2026-12-16; predictions 227-231): curious and Null in the embedding world, the map and calibration of seed 0
# (/Volumes/Touro/MASat/embed/), 1,000 steps, three walks at a time, the curious walks first (artistic results first).
#
#     scripts/e19_seeds.sh start                                  # detached, keeps the Mac awake, log in runs/landsat1/e19_seeds.log
#     scripts/e19_seeds.sh start "argmax 0" "argmax 1" ...        # other jobs: "<config e19_<name>.yaml> <seed>" (e19b: argmax)
#
# Walks in runs/landsat1/e19_<curious|null>_s<seed>/, their logs beside them. A walk with steps.parquet is not repeated.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
LOG=runs/landsat1/e19_seeds.log
PY=.venv/bin/python

case "${1:-}" in
  start)
    nohup "$PY" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i "$0" run "${@:2}" >> "$LOG" 2>&1 < /dev/null &
    echo "started; log in $LOG"
    exit 0 ;;
  run) ;;
  walk)
    c=$2; s=$3; od=runs/landsat1/e19_${c}_s${s}
    if [ -f "$od/steps.parquet" ]; then echo "=== $(date '+%F %T') have e19_${c}_s${s}"; exit 0; fi
    echo "=== $(date '+%F %T') start e19_${c}_s${s}"
    "$PY" -m agent.embed_walk "configs/19_embed/e19_${c}.yaml" --seed "$s" > "runs/landsat1/e19_${c}_s${s}.log" 2>&1 \
      && echo "=== $(date '+%F %T') $(tail -n 1 "runs/landsat1/e19_${c}_s${s}.log")" || echo "=== $(date '+%F %T') FAILED: e19_${c}_s${s}"
    exit 0 ;;
  *) echo "usage: $0 start"; exit 2 ;;
esac

[ -d /Volumes/Touro/MASat/embed ] || { echo "=== $(date '+%F %T') Touro not mounted"; exit 1; }
shift
[ $# -gt 0 ] || set -- "curious 1" "curious 2" "curious 3" "null 1" "null 2" "null 3"
echo "=== $(date '+%F %T') e19 batch: $*; $(df -h / | awk 'NR==2 {print $4}') free"
printf '%s\n' "$@" | xargs -P 3 -L 1 "$0" walk
echo "=== $(date '+%F %T') e19 batch done: $*"
