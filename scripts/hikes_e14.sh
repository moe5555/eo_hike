#!/usr/bin/env bash
# Experiments 14 and 15 (notes/14_mixed/, notes/15_absolute/; predictions 186-194): the e12 mission world, 1,000 steps, seeds 0-3.
# Order (Moe 2026-12-09: mixed-distance first): e14 mixed curious and Null, the current design's new seeds 2-3 (e12_l1_two_top4,
# e12_l1_null), then e15 absolute-yardstick curious and Null.
#
#     scripts/hikes_e14.sh start    # detached, keeps the Mac awake, log in runs/landsat1/hikes_e14.log, one log per walk in runs/landsat1/e14_logs/
#     scripts/hikes_e14.sh stop
#
# As scripts/hikes_e12.sh: three walkers side by side with three threads each; finished walks are not repeated; a watchdog stops the
# batch if the disk has under MIN_FREE_GB left or .git/objects grows by MAX_GIT_GROWTH_MB. Unlike e12, the tile cache is capped
# (CHARTER: LRU, data/cache_cap.py), since mixed-distance walks fetch from all over the mission.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
MIN_FREE_GB=15
MAX_GIT_GROWTH_MB=1000
CAP_GB=15
PIDFILE=runs/landsat1/e14_batch.pgid
LOG=runs/landsat1/hikes_e14.log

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
    mkdir -p runs/landsat1/e14_logs
    nohup .venv/bin/python -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i "$0" run >> "$LOG" 2>&1 < /dev/null &
    echo "started; stop with: scripts/hikes_e14.sh stop"
    exit 0 ;;
  stop) stop_batch "stop command"; exit 0 ;;
  run) ;;
  *) echo "usage: $0 start | stop"; exit 2 ;;
esac

ps -o pgid= -p $$ | tr -d ' ' > "$PIDFILE"
git_mb() { du -sm .git/objects | cut -f1; }
free_gb() { df -g . | awk 'NR==2 {print $4}'; }
if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then stop_batch "only $(free_gb) GB free at the start"; exit 1; fi
.venv/bin/python data/cache_cap.py --cap-gb "$CAP_GB" --every 60 >> runs/landsat1/e14_cache_cap.log 2>&1 &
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
    mkdir -p runs/landsat1/e14_partial
    mv "runs/landsat1/${c}_s${s}" "runs/landsat1/e14_partial/${c}_s${s}_$(date '+%Y%m%d_%H%M%S')"
    echo "=== moved partial ${c}_s${s} to runs/landsat1/e14_partial/"
  fi
  echo "=== $(date '+%F %T') start ${c}_s${s}"
  if .venv/bin/python -m agent.walk "$cfg" --seed "$s" > "runs/landsat1/e14_logs/${c}_s${s}.log" 2>&1; then
    tail -n 1 "runs/landsat1/e14_logs/${c}_s${s}.log"
  else
    echo "=== FAILED: ${c}_s${s}"
  fi
}
export -f walk
echo "=== $(date '+%F %T') e14 + e15, $(free_gb) GB free"
jobs_list=""
for s in 0 1 2 3; do
  for cfg in configs/14_mixed/e14_l1_two_top4_mixed.yaml configs/14_mixed/e14_l1_null_mixed.yaml; do jobs_list+="$cfg $s"$'\n'; done
done
for s in 2 3; do
  for cfg in configs/12_two_eye/e12_l1_two_top4.yaml configs/12_two_eye/e12_l1_null.yaml; do jobs_list+="$cfg $s"$'\n'; done
done
for s in 0 1 2 3; do
  for cfg in configs/15_absolute/e15_l1_two_top4_abs.yaml configs/15_absolute/e15_l1_null_abs.yaml; do jobs_list+="$cfg $s"$'\n'; done
done
printf '%s' "$jobs_list" | xargs -P 3 -L 1 bash -c 'walk "$0" "$1"'
echo "=== $(date '+%F %T') e14 + e15 done, $(free_gb) GB free"
kill "$watchdog" "$capper" 2>/dev/null
rm -f "$PIDFILE"
