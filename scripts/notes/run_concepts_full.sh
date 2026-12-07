#!/usr/bin/env bash
# Step 4 full run: concept extraction over all MIMIC-IV-Note notes, as a background job.
#
#   bash scripts/notes/run_concepts_full.sh            # start (or resume) in the background
#   tail -n 3 logs/concepts_full*.log                  # check progress
#   pkill -f "extract_concepts.py --note-dir"          # stop; rerun the start command to resume
#
# Settings (environment variables):
#   NOTE_DIR  folder with radiology.csv.gz and discharge.csv.gz (default: the MacBook location)
#   K         number of shards (default 3; keep it fixed between restarts so chunks are reused)
#   PARALLEL  shards running at the same time (default 1). Each process needs ~6-8 GB RAM.
#             MacBook 24 GB: PARALLEL=1.  Cluster with 118 GB: K=8 PARALLEL=8.
# Each shard saves 20,000-note chunks; a restart skips finished chunks.
set -euo pipefail
NOTE_DIR="${NOTE_DIR:-$HOME/PhD_ULisboa/Clinical Datasets/MIMIC/mimic-iv-note-2.2/note}"
K="${K:-3}"
PARALLEL="${PARALLEL:-1}"
OUT=data/notes/concepts
mkdir -p "$OUT" logs
[ -f "$NOTE_DIR/radiology.csv.gz" ] || { echo "Not found: $NOTE_DIR/radiology.csv.gz (set NOTE_DIR)"; exit 1; }

if pgrep -f "extract_concepts.py --note-dir" > /dev/null; then
  echo "A concept extraction job is already running. Check: tail -n 3 logs/concepts_full*.log"; exit 1
fi

KEEPAWAKE=""; command -v caffeinate > /dev/null && KEEPAWAKE="caffeinate -i"   # macOS only
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 POLARS_MAX_THREADS=2
export NOTE_DIR OUT K
for ((w = 0; w < PARALLEL; w++)); do
  LOG="logs/concepts_full_w${w}.log"
  # worker w handles shards w, w+PARALLEL, w+2*PARALLEL, ... one after another
  nohup $KEEPAWAKE nice -n 19 bash -c '
    for ((i = '"$w"'; i < K; i += '"$PARALLEL"')); do
      echo "=== shard $i of $K started $(date) ==="
      python scripts/notes/extract_concepts.py --note-dir "$NOTE_DIR" --out-dir "$OUT" \
        --all --num-shards "$K" --shard "$i" || exit 1
    done
    echo "=== WORKER FINISHED $(date) ==="
  ' >> "$LOG" 2>&1 &
  echo "worker $w started (pid $!), log: $LOG"
done
echo "Running in the background; you can close this window or log out."
