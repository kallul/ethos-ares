#!/usr/bin/env bash
# Step 4 full run: concept extraction over all MIMIC-IV-Note notes, in parallel shards.
# Usage (repo root, notes-nlp env active):  bash scripts/notes/run_concepts_full.sh [NUM_SHARDS]
# Safe to rerun after an interruption: finished chunks are skipped.
set -euo pipefail
K="${1:-3}"
NOTE_DIR="$HOME/PhD_ULisboa/Clinical Datasets/MIMIC/mimic-iv-note-2.2/note"
OUT=data/notes/concepts
mkdir -p "$OUT" logs
for ((i = 0; i < K; i++)); do
  # caffeinate -i keeps the Mac awake while the job runs (lid must stay open, or use power + external display)
  caffeinate -i python scripts/notes/extract_concepts.py --note-dir "$NOTE_DIR" --out-dir "$OUT" \
    --all --num-shards "$K" --shard "$i" > "logs/concepts_shard_${i}.log" 2>&1 &
  echo "shard $i started (pid $!), log: logs/concepts_shard_${i}.log"
done
echo "Watch progress with:  tail -n 2 logs/concepts_shard_*.log"
wait
echo "All shards finished."
