#!/usr/bin/env bash
# Experiment 18 (notes/brief_direction_rule.md; predictions 216-220): radius by direction, reinforce / diminish / zero, curious and
# Null, the e12 mission world, 1,000 steps, seeds 0-3: 24 walks. Order: seed by seed, the curious walker first within each seed
# (artistic results first), so each seed's six walks are complete before the next seed starts.
#
#     scripts/hikes_e18.sh start    # detached, keeps the Mac awake, log in runs/landsat1/hikes_e18.log, one log per walk in runs/landsat1/e18_logs/
#     scripts/hikes_e18.sh stop
#
# As scripts/hikes_e14.sh: three walkers side by side, finished walks are not repeated, a watchdog stops the batch on low disk or
# .git growth, and the tile cache is capped (LRU, data/cache_cap.py) at 100 GB. Since 2026-12-15 the cache is on Touro
# (data/landsat1/cache is a symlink to /Volumes/Touro/MASat/landsat1_cache), excluded from Time Machine.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
MIN_FREE_GB=15
MAX_GIT_GROWTH_MB=1000
CAP_GB=100
PIDFILE=runs/landsat1/e18_batch.pgid
LOG=runs/landsat1/hikes_e18.log

stop_batch() {
  [ -f "$PIDFILE" ] || { echo "no batch running"; return 0; }
  local pg
  pg=$(cat "$PIDFILE")
  rm -f "$PIDFILE"
  echo "=== $(date '+%F %T') stopping batch ($1)" >> "$LOG"
  kill -TERM -- "-$pg" 2>/dev/null
}

case "${1:-}" in
  start)
    [ -f "$PIDFILE" ] && { echo "already running, group $(cat "$PIDFILE")"; exit 1; }
    mkdir -p runs/landsat1/e18_logs
    nohup .venv/bin/python -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i "$0" run >> "$LOG" 2>&1 < /dev/null &
    echo "started; stop with: scripts/hikes_e18.sh stop"
    exit 0 ;;
  stop) stop_batch "stop command"; exit 0 ;;
  run) ;;
  *) echo "usage: $0 start | stop"; exit 2 ;;
esac

ps -o pgid= -p $$ | tr -d ' ' > "$PIDFILE"
git_mb() { du -sm .git/objects | cut -f1; }
free_gb() { df -g . | awk 'NR==2 {print $4}'; }
if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then stop_batch "only $(free_gb) GB free at the start"; exit 1; fi
.venv/bin/python data/cache_cap.py --cap-gb "$CAP_GB" --every 60 >> runs/landsat1/e18_cache_cap.log 2>&1 &
capper=$!
(
  base=$(git_mb)
  while sleep 30; do
    free=$(free_gb) git=$(git_mb)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then stop_batch "only ${free} GB free"; fi
    if [ $((git - base)) -gt "$MAX_GIT_GROWTH_MB" ]; then stop_batch ".git/objects grew from ${base} to ${git} MB"; fi
  done
) &
watchdog=$!

walk() {
  local cfg=$1 s=$2
  local c
  c=$(basename "$cfg" .yaml)
  [ -f "runs/landsat1/${c}_s${s}/final.pt" ] && { echo "=== have ${c}_s${s}"; return; }
  if [ -d "runs/landsat1/${c}_s${s}" ]; then
    mkdir -p runs/landsat1/e18_partial
    mv "runs/landsat1/${c}_s${s}" "runs/landsat1/e18_partial/${c}_s${s}_$(date '+%Y%m%d_%H%M%S')"
    echo "=== moved partial ${c}_s${s} to runs/landsat1/e18_partial/"
  fi
  echo "=== $(date '+%F %T') start ${c}_s${s}"
  if .venv/bin/python -m agent.walk "$cfg" --seed "$s" > "runs/landsat1/e18_logs/${c}_s${s}.log" 2>&1; then
    tail -n 1 "runs/landsat1/e18_logs/${c}_s${s}.log"
  else
    echo "=== FAILED: ${c}_s${s}"
  fi
}
export -f walk
echo "=== $(date '+%F %T') e18, $(free_gb) GB free"
jobs_list=""
for s in 0 1 2 3; do
  for w in two_top4 null; do
    for g in reinforce diminish zero; do jobs_list+="configs/18_direction/e18_l1_${w}_${g}.yaml $s"$'\n'; done
  done
done
printf '%s' "$jobs_list" | xargs -P 3 -L 1 bash -c 'walk "$0" "$1"'
echo "=== $(date '+%F %T') e18 done, $(free_gb) GB free"
kill "$watchdog" "$capper" 2>/dev/null
rm -f "$PIDFILE"
