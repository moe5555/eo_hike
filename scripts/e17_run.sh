#!/bin/zsh
# Experiment 17: all ten walks in sequence, seed 0 of every condition first (so a full first set exists early).
# caffeinate keeps the Mac awake; logs in logs/e17/. Ollama must be serving (ollama serve).
cd "$(dirname "$0")/.."
mkdir -p logs/e17
for s in 0 1; do
  for p in random neutral curator geographer media_archaeologist; do
    [[ -f runs/landsat1/e17_llm_${p}_s${s}/final.pt ]] && continue
    echo "$(date '+%F %T') start $p s$s" >> logs/e17/queue.log
    caffeinate -i .venv/bin/python -m agent.llm_walk configs/17_llm/e17_llm.yaml --persona $p --seed $s > logs/e17/${p}_s${s}.log 2>&1
    echo "$(date '+%F %T') end $p s$s exit $?" >> logs/e17/queue.log
  done
done
