#!/usr/bin/env bash
# Step 4 full run: concept extraction over all MIMIC-IV-Note notes, as a gentle background job.
#
#   bash scripts/notes/run_concepts_full.sh            # start (or resume) in the background
#   tail -n 3 logs/concepts_full.log                   # check progress
#   pkill -f extract_concepts.py                       # stop; rerun the start command to resume
#
# Design (after a 3-process run froze a 24 GB MacBook):
#   * ONE process at a time: shards 0,1,2 run one after another, so the UMLS index is in memory once.
#   * nice -n 19 and one thread per library: the Mac stays usable while it runs.
#   * nohup: the job keeps running if you close the terminal window.
#   * caffeinate -i: the Mac does not idle-sleep while it runs (lid open, on power).
#   * Each shard saves 20,000-note chunks; a restart skips finished chunks, so stop/resume freely.
# Expect about 24 h of processing in total; it can be spread over several sessions.
set -euo pipefail
K=3   # keep at 3 so chunks from any earlier 3-shard attempt are reused
NOTE_DIR="$HOME/PhD_ULisboa/Clinical Datasets/MIMIC/mimic-iv-note-2.2/note"
OUT=data/notes/concepts
LOG=logs/concepts_full.log
mkdir -p "$OUT" logs

if pgrep -f "extract_concepts.py --note-dir" > /dev/null; then
  echo "A concept extraction job is already running. Check: tail -n 3 $LOG"; exit 1
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 POLARS_MAX_THREADS=2
nohup caffeinate -i nice -n 19 bash -c '
  for ((i = 0; i < '"$K"'; i++)); do
    echo "=== shard $i of '"$K"' started $(date) ==="
    python scripts/notes/extract_concepts.py --note-dir "'"$NOTE_DIR"'" --out-dir "'"$OUT"'" \
      --all --num-shards '"$K"' --shard "$i" || exit 1
  done
  echo "=== ALL SHARDS FINISHED $(date) ==="
' >> "$LOG" 2>&1 &
echo "Started in the background (pid $!). You can close this window."
echo "Progress:  tail -n 3 $LOG      Stop:  pkill -f extract_concepts.py"
