#!/usr/bin/env bash
# Step 4 demo run: concepts only for the 100 MIMIC-IV demo patients (a few minutes).
# Output feeds Step 5 (concept tokens) development on the demo MEDS dataset.
set -euo pipefail
NOTE_DIR="${NOTE_DIR:-$HOME/PhD_ULisboa/Clinical Datasets/MIMIC/mimic-iv-note-2.2/note}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 10 python scripts/notes/extract_concepts.py --note-dir "$NOTE_DIR" \
  --out-dir data/notes/concepts_demo --all --num-shards 1 --shard 0 \
  --subjects-from "${DEMO_MEDS:-data/demo-meds-ed}"
