#!/usr/bin/env bash
# Note-type check for the chart-time inflation: hybrid variant C-h = radiology reports at chart time,
# discharge summaries at store time, same notes and concept vocabulary as C-s / C-c.
#   C-h - C-s : inflation from placing radiology at chart time
#   C-c - C-h : the rest, from placing discharge summaries at chart time
# Run from the repo root (any conda env active is fine; the two envs are called by path):
#   nohup bash scripts/baselines/run_hybrid.sh > logs/medstab_hybrid.log 2>&1 &
# Every step is skipped when its output exists, so a rerun resumes.
set -euo pipefail
ENVS=${ENVS:-/media/generalstorage3/arifulstorage/environments}
ETHOS_PY=$ENVS/ethos/bin/python
export PATH=$ENVS/medstab/bin:$PATH          # python + meds-tab CLIs of the medstab env from here on
export XGB_THREADS=${XGB_THREADS:-20}
TASKS=${TASKS:-"prolonged_stay_L24 prolonged_stay_L48"}
MEDS=data/mimic-2.2-meds-ed
OUT=$MEDS-concepts-h
log() { echo "[$(date '+%F %T')] $*"; }

# 1. build C-h (ethos env, like the other variants)
if [ ! -f "$OUT/concept_events_report.json" ]; then
  log "build C-h: radiology at charttime, discharge summaries at storetime, C-s vocabulary"
  OMP_NUM_THREADS=4 POLARS_MAX_THREADS=8 $ETHOS_PY scripts/notes/add_concept_events.py \
    --meds-dir $MEDS --notes data/notes/note_availability.parquet --concepts data/notes/concepts \
    --out-dir $OUT --placement storetime --charttime-types RR,AR \
    --vocab-from $MEDS-concepts-s/concept_vocab.csv --overwrite
fi

# 2. MEDS-Tab view for ch (labels are rebuilt identically from b0)
if [ ! -d data/medstab/views/ch/data ]; then
  log "MEDS-Tab view for ch"
  python scripts/baselines/prepare_medstab.py --out data/medstab --tuning-shards "${TUNING_SHARDS:-13}" \
    --variant b0=$MEDS --variant ch=$OUT
fi

# 3. describe + tabularize ch for the landmarks of these tasks (no sweep)
log "tabularize ch"
VARIANTS=ch TASKS="$TASKS" TABULARIZE_ONLY=1 bash scripts/baselines/run_medstab.sh

# 4. refit ch with B0's best hyperparameters, 3 seeds (b0, cs, cc fits exist and are skipped)
log "refit ch"
python scripts/baselines/refit_fixed.py fit --tasks $TASKS --variants b0 cs ch cc

# 5. table: variants in the order b0, cs, ch, cc, so each column is a step in placement
log "evaluate"
python scripts/baselines/refit_fixed.py evaluate --tasks $TASKS --variants b0 cs ch cc --out results/medstab_hybrid
log "all done"
