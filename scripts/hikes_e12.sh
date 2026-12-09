#!/usr/bin/env bash
# Experiment 12 (notes/12_two_eye/, brief notes/brief_landsat_pipeline.md E14): the short factorial of the two-eye walker on the e10
# pass world in sqrt tone, 1,000 steps, seeds 0-1, plus the two replayed-schedule controls (stopped 2026-11-12 after 6 walks). `start l1`
# walks the same nine conditions on the whole Landsat 1 mission (e12_l1_*, the revisit rule, born in South Dakota).
#
#     scripts/hikes_e12.sh start l1          # the mission factorial
#     scripts/hikes_e12.sh start factorial   # detached, keeps the Mac awake, log in runs/landsat1/hikes_e12.log, one log per walk in runs/landsat1/e12_logs/
#     scripts/hikes_e12.sh stop
#
# As scripts/hikes_e09.sh: three walkers side by side with three threads each; finished walks are not repeated; a watchdog stops the
# batch if the disk has under MIN_FREE_GB left or .git/objects grows by MAX_GIT_GROWTH_MB.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
MIN_FREE_GB=10
MAX_GIT_GROWTH_MB=1000
PIDFILE=runs/landsat1/e12_batch.pgid
LOG=runs/landsat1/hikes_e12.log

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
    mkdir -p runs/landsat1/e12_logs
    case "${2:-}" in factorial|l1) ;; *) echo "usage: $0 start factorial|l1"; exit 2 ;; esac
    nohup .venv/bin/python -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i "$0" run "$2" >> "$LOG" 2>&1 < /dev/null &
    echo "started; stop with: scripts/hikes_e12.sh stop"
    exit 0 ;;
  stop) stop_batch "stop command"; exit 0 ;;
  run) ;;
  *) echo "usage: $0 start <stage> | stop"; exit 2 ;;
esac

ps -o pgid= -p $$ | tr -d ' ' > "$PIDFILE"
git_mb() { du -sm .git/objects | cut -f1; }
free_gb() { df -g . | awk 'NR==2 {print $4}'; }
if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then stop_batch "only $(free_gb) GB free at the start"; exit 1; fi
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
  local c=$1 s=$2 extra=${3:-}
  [ -f "runs/landsat1/${c}_s${s}/final.pt" ] && { echo "=== have ${c}_s${s}"; return; }
  if [ -d "runs/landsat1/${c}_s${s}" ]; then
    mkdir -p runs/landsat1/e12_partial
    mv "runs/landsat1/${c}_s${s}" "runs/landsat1/e12_partial/${c}_s${s}_$(date '+%Y%m%d_%H%M%S')"
    echo "=== moved partial ${c}_s${s} to runs/landsat1/e12_partial/"
  fi
  echo "=== $(date '+%F %T') start ${c}_s${s}"
  if .venv/bin/python -m agent.walk "configs/12_two_eye/${c}.yaml" --seed "$s" $extra > "runs/landsat1/e12_logs/${c}_s${s}.log" 2>&1; then
    tail -n 1 "runs/landsat1/e12_logs/${c}_s${s}.log"
  else
    echo "=== FAILED: ${c}_s${s}"
  fi
}
export -f walk
echo "=== $(date '+%F %T') stage ${2}, $(free_gb) GB free"
prefix=e12_
[ "$2" = l1 ] && prefix=e12_l1_
jobs_list=""
for s in 0 1; do
  for c in v1 null grid_mean grid_top4 grid_top1 two_top4 two_top4_g2 two_top4_shifted two_top4_shuffled; do
    jobs_list+="${prefix}${c} $s"$'\n'
  done
done
printf '%s' "$jobs_list" | xargs -P 3 -L 1 bash -c 'walk "$0" "$1"'
echo "=== $(date '+%F %T') stage ${2} done, $(free_gb) GB free"
kill "$watchdog" 2>/dev/null
rm -f "$PIDFILE"
