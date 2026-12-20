#!/usr/bin/env bash
# MEDS-Tab + XGBoost baseline for every timeline variant x task (CPU only). Run from the repo root.
#
#   VARIANTS="b0 cs cc" TASKS="hospital_mortality_L0 ..." THREADS=16 N_TRIALS=25 N_JOBS=2 XGB_THREADS=8 \
#     nohup bash scripts/baselines/run_medstab.sh > logs/medstab.log 2>&1 &
#
# Steps (each skipped when its output exists, so a rerun resumes):
#   1. prepare_medstab.py   views (symlinks) + labels, once            -> $ROOT/views, $ROOT/tasks
#   2. meds-tab-describe    per variant                                -> $ROOT/runs/<v>/metadata
#   3. tabularize static + time series, per variant x landmark         -> $ROOT/runs/<v>/<L0|L24|L48>/tabularize
#      (tasks with the same landmark share prediction times, so they share features; checked in step 1)
#   4. meds-tab-model       XGBoost Optuna sweep, best on tuning AUROC -> $ROOT/models/<v>/<task>/<time>/best_trial
#   5. evaluate_medstab.py  held-out AUROC/AUPRC/Brier + paired deltas -> results/medstab_xgb.{csv,md}
set -euo pipefail

ROOT=${ROOT:-data/medstab}
THREADS=${THREADS:-16}            # threads for tabularization (native engine)
N_TRIALS=${N_TRIALS:-25}          # Optuna trials per variant x task
N_JOBS=${N_JOBS:-2}               # trials run at once; each uses XGB_THREADS threads (~10-15 GB each)
export XGB_THREADS=${XGB_THREADS:-8}
VARIANTS=${VARIANTS:-"b0 cs cc"}
TUNING_SHARDS=${TUNING_SHARDS:-13}   # train shard(s) held out for model selection (14 train shards: 0-13)
N_BOOT=${N_BOOT:-1000}
TASKS=${TASKS:-"hospital_mortality_L0 icu_admission_L0 prolonged_stay_L0 composite_L0 hospital_mortality_L24 prolonged_stay_L24 hospital_mortality_L48 prolonged_stay_L48"}
CONF=$(cd "$(dirname "$0")" && pwd)/medstab_conf
declare -A SRC=( [b0]=data/mimic-2.2-meds-ed
                 [ms]=data/mimic-2.2-meds-ed-notes-s       [mc]=data/mimic-2.2-meds-ed-notes-c
                 [cs]=data/mimic-2.2-meds-ed-concepts-s    [cc]=data/mimic-2.2-meds-ed-concepts-c
                 [ch]=data/mimic-2.2-meds-ed-concepts-h )  # ch: radiology at charttime, discharge summaries at storetime

log() { echo "[$(date '+%F %T')] $*"; }

# Run in our own process group, so the watchdog can stop every process of the run (joblib/loky workers are
# grandchildren of this script, which a plain "pkill -P" misses).
if [ -z "${MEDSTAB_GROUP:-}" ]; then
  export MEDSTAB_GROUP=1
  exec setsid -w bash "$0" "$@"
fi
PGID=$(ps -o pgid= -p $$ | tr -d ' ')

# Only one run per output folder: two runs on the same tasks race on (and delete) each other's caches.
mkdir -p "$ROOT"
exec 9>"$ROOT/.run.lock"
if ! flock -n 9; then
  echo "Another run_medstab.sh is already running on $ROOT (see: pgrep -af run_medstab). Not starting a second one."
  exit 1
fi

# Memory watchdog: every 3 s, stop the whole run if available memory drops below MIN_FREE_GB (protects the
# shared node: tamega went down when four trials built their training matrices at once). It also keeps the
# lowest available memory seen, reported after each step, to size N_JOBS.
MIN_FREE_GB=${MIN_FREE_GB:-20}
MEMFILE=$(mktemp)
echo 100000 > "$MEMFILE"
( while sleep 3; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    [ "$avail" -lt "$(cat "$MEMFILE")" ] && echo "$avail" > "$MEMFILE"
    if [ "$avail" -lt "$MIN_FREE_GB" ]; then
      echo "[watchdog $(date '+%F %T')] only ${avail} GB available: stopping the MEDS-Tab run"
      kill -TERM -- "-$PGID"; sleep 10; kill -KILL -- "-$PGID"; exit
    fi
  done ) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true; rm -f "$MEMFILE"' EXIT
memlog() { log "$1 (lowest available memory so far: $(cat "$MEMFILE") GB)"; }

# 1. views + labels (b0 first: it defines the labels)
if [ ! -f "$ROOT/tasks/labels_report.json" ]; then
  args=(--variant "b0=${SRC[b0]}")
  for v in $VARIANTS; do [ "$v" = b0 ] || args+=(--variant "$v=${SRC[$v]}"); done
  log "prepare views + labels: $VARIANTS"
  python scripts/baselines/prepare_medstab.py --out "$ROOT" --tuning-shards "$TUNING_SHARDS" "${args[@]}"
fi

for v in $VARIANTS; do
  VIEW=$ROOT/views/$v/data
  [ -d "$VIEW" ] || { echo "missing view $VIEW: delete $ROOT/tasks/labels_report.json and rerun"; exit 1; }
  if [ ! -f "$ROOT/runs/$v/metadata/codes.parquet" ]; then
    log "$v: describe"
    meds-tab-describe "input_dir=$VIEW" "output_dir=$ROOT/runs/$v"
  fi
  for t in $TASKS; do
    OUT=$ROOT/runs/$v/${t##*_}     # features shared by all tasks of this landmark
    COMMON=("input_dir=$VIEW" "output_dir=$OUT" "input_label_dir=$ROOT/tasks/$t/" "native.threads=$THREADS")
    if [ ! -f "$OUT/.tabularized" ]; then
      mkdir -p "$OUT" && cp -r "$ROOT/runs/$v/metadata" "$OUT/"
      log "$v/${t##*_}: tabularize (with $t labels)"
      meds-tab-tabularize-static "${COMMON[@]}"
      meds-tab-tabularize-time-series "${COMMON[@]}"
      touch "$OUT/.tabularized"
    fi
    if [ -n "${TABULARIZE_ONLY:-}" ]; then log "$v/$t: tabularized (TABULARIZE_ONLY: no sweep)"; continue; fi
    if ! ls "$ROOT/models/$v/$t"/*/best_trial/held_out_predictions.parquet >/dev/null 2>&1; then
      # Build this task's train/tuning/held-out matrix caches in ONE process first (a 1-round model), so the
      # parallel trials only read them (memory-mapped) instead of each building its own copy at once.
      log "$v/$t: build matrix cache (single process)"
      meds-tab-model --config-dir "$CONF" "${COMMON[@]}" model_launcher=xgboost_ethos \
        "output_model_dir=$ROOT/warmup/$v/$t/" "task_name=$t" \
        model_launcher.training_params.num_boost_round=1 model_launcher.training_params.early_stopping_rounds=1 \
        > "$ROOT/warmup_${v}_${t}.log" 2>&1 || { tail -20 "$ROOT/warmup_${v}_${t}.log"; exit 1; }
      memlog "$v/$t: cache ready"
      log "$v/$t: XGBoost sweep ($N_TRIALS trials, $N_JOBS at once x $XGB_THREADS threads)"
      meds-tab-model --multirun --config-dir "$CONF" "${COMMON[@]}" \
        "output_model_dir=$ROOT/models/$v/$t/" "task_name=$t" model_launcher=xgboost_ethos \
        "hydra.sweeper.n_trials=$N_TRIALS" "hydra.sweeper.n_jobs=$N_JOBS"
      # a task's matrices are not needed once its sweep is done; keep the disk cache small
      rm -rf "$OUT/.cache/matrices"
      memlog "$v/$t: sweep done"
    fi
    log "$v/$t: done"
  done
done

[ -n "${TABULARIZE_ONLY:-}" ] && { log "all done (TABULARIZE_ONLY)"; exit 0; }
log "evaluate"
python scripts/baselines/evaluate_medstab.py --models "$ROOT/models" --ref b0 --n-boot "$N_BOOT" --out results/medstab_xgb
log "all done"
