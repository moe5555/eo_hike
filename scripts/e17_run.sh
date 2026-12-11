#!/bin/zsh
# Experiment 17: the ten walks in sequence. The artist-curator first (Moe 2026-12-11: artistic results come first), then its controls
# at seed 0 (neutral, random), then the other lenses, then the rest of seed 1.
# caffeinate keeps the Mac awake; logs in logs/e17/. Ollama must be serving (ollama serve).
cd "$(dirname "$0")/.."
cfg=${1:-e17_vlm}   # e17_vlm (Gemma, seeing; Moe 2026-12-11) or e17_llm (Mistral, blind)
mkdir -p logs/e17
for ps in curator:0 curator:1 neutral:0 random:0 geographer:0 media_archaeologist:0 neutral:1 random:1 geographer:1 media_archaeologist:1; do
  p=${ps%%:*}; s=${ps##*:}
  [[ -f runs/landsat1/${cfg}_${p}_s${s}/final.pt ]] && continue
  echo "$(date '+%F %T') start $cfg $p s$s" >> logs/e17/queue.log
  caffeinate -i .venv/bin/python -m agent.llm_walk configs/17_llm/${cfg}.yaml --persona $p --seed $s > logs/e17/${cfg}_${p}_s${s}.log 2>&1
  echo "$(date '+%F %T') end $cfg $p s$s exit $?" >> logs/e17/queue.log
done
