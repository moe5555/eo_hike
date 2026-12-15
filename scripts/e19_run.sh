#!/usr/bin/env bash
# Experiment 19 (notes/brief_embedding_navigation.md; predictions 221-226): the wanderer in the embedding world, first round.
# Waits for the pool fetch, fetches once more what failed, builds the map (glances, 20 epochs, embedding, calibration), waits for the
# e18 batch to finish (the Mac's CPU), then walks curious and Null, seed 0, 1,000 steps (the curious walker first: artistic results first).
#
#     scripts/e19_run.sh start    # detached, keeps the Mac awake, log in runs/landsat1/e19_run.log
#
# Data on Touro (/Volumes/Touro/MASat/embed/); the walks' logs in runs/landsat1/e19_*_s0/. Finished steps are not repeated.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
EMBED=/Volumes/Touro/MASat/embed
LOG=runs/landsat1/e19_run.log
PY=.venv/bin/python

case "${1:-}" in
  start)
    nohup "$PY" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' caffeinate -i "$0" run >> "$LOG" 2>&1 < /dev/null &
    echo "started; log in $LOG"
    exit 0 ;;
  run) ;;
  *) echo "usage: $0 start"; exit 2 ;;
esac

say() { echo "=== $(date '+%F %T') $*"; }
step() {  # name, done-marker, command...
  local name=$1 marker=$2; shift 2
  if [ -e "$marker" ]; then say "have $name"; return 0; fi
  say "start $name"
  "$@" || { say "FAILED: $name"; exit 1; }
}

pid=$(cat "$EMBED/fetch.pid" 2>/dev/null)
while [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; do sleep 300; done
say "pool fetch ended"
"$PY" data/landsat1_embed.py fetch --workers 16 2>&1 | grep -v "embed pool:" | tail -n 8   # the stragglers (existing files are skipped)
step glances "$EMBED/glances.done" bash -c "$PY data/landsat1_embed.py glances && touch $EMBED/glances.done"
step map "$EMBED/map.done" bash -c "$PY data/landsat1_embed.py train && touch $EMBED/map.done"
step embedding "$EMBED/embedding.done" bash -c "$PY data/landsat1_embed.py embed && touch $EMBED/embedding.done"
step calibration "$EMBED/calibration.done" bash -c "$PY data/landsat1_embed.py calibrate && touch $EMBED/calibration.done"
step quirks "$EMBED/quirks.done" bash -c "$PY data/landsat1_embed.py quirks && touch $EMBED/quirks.done"

while [ -f runs/landsat1/e18_batch.pgid ]; do sleep 300; done
say "e18 batch not running"
for c in curious null; do
  od=runs/landsat1/e19_${c}_s0
  if [ -f "$od/steps.parquet" ]; then say "have e19_${c}_s0"; continue; fi
  say "start e19_${c}_s0"
  "$PY" -m agent.embed_walk "configs/19_embed/e19_${c}.yaml" --seed 0 > "runs/landsat1/e19_${c}_s0.log" 2>&1 \
    && tail -n 1 "runs/landsat1/e19_${c}_s0.log" || say "FAILED: e19_${c}_s0"
done
say "e19 round 1 done"
