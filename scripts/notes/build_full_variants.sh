#!/usr/bin/env bash
# Build and tokenize every timeline variant on the full MIMIC-IV + ED cohort (CPU only).
#
#   B0         structured events only                       data/tokenized_datasets/mimic_ed
#   M-s / M-c  + note markers, store-time / chart-time      .../mimic_ed_notes_s, mimic_ed_notes_c
#   C-s / C-c  + markers and concept tokens                 .../mimic_ed_concepts_s, mimic_ed_concepts_c
#
# Run from the repo root in the ethos env, in the background:
#   nohup bash scripts/notes/build_full_variants.sh > logs/build_full.log 2>&1 &
# Every step is skipped when its output already exists, so a rerun resumes after a crash or reboot.
# Settings: DATASETS (MIMIC folder), TOK_WORKERS (tokenizer workers; ~35 GB RAM each, default 2).
set -euo pipefail
DATASETS="${DATASETS:-/media/generalstorage3/arifulstorage/ethos-phase1/datasets}"
TOK_WORKERS="${TOK_WORKERS:-2}"
MEDS=data/mimic-2.2-meds-ed
NOTES=data/notes/note_availability.parquet
CONCEPTS=data/notes/concepts
TOK=data/tokenized_datasets
stamp() { echo "=== $(date '+%F %T') $* ==="; }

[ -d "$MEDS/data/train" ] || { echo "Missing $MEDS/data/train: run the MEDS extraction first"; exit 1; }
[ -d "$CONCEPTS" ] || { echo "Missing $CONCEPTS: run the concept extraction first"; exit 1; }
export OMP_NUM_THREADS=4 POLARS_MAX_THREADS=8

# 1) Note availability table (Step 2) on this machine
if [ ! -f "$NOTES" ]; then
  stamp "note availability"
  python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
  python scripts/notes/build_note_availability.py --note-dir "$DATASETS/mimic-iv-note-2.2/note" \
    --hosp-dir "$DATASETS/mimic-iv-2.2/hosp"
fi

# 2) MEDS variants with notes (Steps 3 and 5)
for p in s c; do
  place=$([ "$p" = s ] && echo storetime || echo charttime)
  if [ ! -d "$MEDS-notes-$p/data" ]; then
    stamp "M-$p: note markers ($place)"
    python scripts/notes/add_note_events.py --meds-dir "$MEDS" --notes "$NOTES" \
      --out-dir "$MEDS-notes-$p" --placement "$place" --overwrite
  fi
  if [ ! -d "$MEDS-concepts-$p/data" ]; then
    stamp "C-$p: markers + concept tokens ($place)"
    python scripts/notes/add_concept_events.py --meds-dir "$MEDS" --notes "$NOTES" \
      --concepts "$CONCEPTS" --out-dir "$MEDS-concepts-$p" --placement "$place" --overwrite
  fi
done

# 3) Tokenize each variant: train first (builds the vocabulary), then test with that vocabulary
tokenize() {  # $1 = MEDS dir, $2 = tokenized name
  local out="$TOK/$2"
  if ls "$out"/test/*.safetensors > /dev/null 2>&1; then echo "skip $2 (tokenized)"; return; fi
  stamp "tokenize $2 (train)"
  ethos_tokenize -m worker="range(0,$TOK_WORKERS)" input_dir="$1/data/train" output_dir="$out" out_fn=train
  stamp "tokenize $2 (test)"
  ethos_tokenize -m worker="range(0,$TOK_WORKERS)" input_dir="$1/data/test" vocab="$out/train" output_dir="$out" out_fn=test
}
tokenize "$MEDS"               mimic_ed
tokenize "$MEDS-notes-s"       mimic_ed_notes_s
tokenize "$MEDS-concepts-s"    mimic_ed_concepts_s
tokenize "$MEDS-notes-c"       mimic_ed_notes_c
tokenize "$MEDS-concepts-c"    mimic_ed_concepts_c

stamp "ALL VARIANTS BUILT"
for d in mimic_ed mimic_ed_notes_s mimic_ed_concepts_s mimic_ed_notes_c mimic_ed_concepts_c; do
  echo "$d: $(ls $TOK/$d/train/vocab_t*.csv 2>/dev/null | xargs -n1 basename) | train files $(ls $TOK/$d/train/*.safetensors | wc -l) | test files $(ls $TOK/$d/test/*.safetensors | wc -l)"
done
