#!/bin/zsh
# Experiment 17, curious against Null (Moe 2026-12-11): Gemma and the curator prompt held fixed. The Null's seeds 0-1 first (the curious ones
# exist), then seeds 2-3 of both. caffeinate keeps the Mac awake; logs in logs/e17/. Ollama must be serving.
cd "$(dirname "$0")/.."
mkdir -p logs/e17
for cs in e17_world_null:0 e17_world_null:1 e17_world:2 e17_world_null:2 e17_world:3 e17_world_null:3; do
  cfg=${cs%%:*}; s=${cs##*:}
  [[ -f runs/landsat1/${cfg}_curator_s${s}/final.pt ]] && continue
  echo "$(date '+%F %T') start $cfg curator s$s" >> logs/e17/queue.log
  caffeinate -i .venv/bin/python -m agent.llm_walk configs/17_llm/${cfg}.yaml --persona curator --seed $s > logs/e17/${cfg}_curator_s${s}.log 2>&1
  echo "$(date '+%F %T') end $cfg curator s$s exit $?" >> logs/e17/queue.log
done
