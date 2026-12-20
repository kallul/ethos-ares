#!/usr/bin/env python
"""Step 5 - Strategy C: add note markers AND note concept tokens to a MEDS cohort.

For every note placed in the timeline (same placement rules as Step 3), the output gets:

    NOTE//RADIOLOGY                 the marker (as in strategy M)
    CONCEPT//C0032285               one row per kept concept, at the same timestamp
    CONCEPT//NEG  CONCEPT//C0032326 a negated concept is preceded by a NEG modifier row

so ETHOS sees e.g.  NOTE//RADIOLOGY CONCEPT//C0032285 CONCEPT//NEG CONCEPT//C0032326.

Concept selection (no information from test patients):
  * mentions flagged hypothetical or family history are dropped;
  * duplicates within a note collapse to one (cui, negated) pair;
  * vocabulary = the --vocab-size concepts appearing in the most TRAIN-split notes
    (document frequency, at least --min-notes notes); anything else is dropped in every split,
    which also keeps the tokenizer from meeting a code that train lacks;
  * per note, at most --max-per-note concepts, taken in section priority order
    (radiology: impression > findings > full; discharge: diagnosis > chief complaint > HPI),
    then in reading order.

Usage (repo root, ethos env):
  python scripts/notes/add_concept_events.py \
      --meds-dir data/demo-meds-ed --notes data/notes/note_availability.parquet \
      --concepts data/notes/concepts_demo --out-dir data/demo-meds-ed-concepts-s \
      --placement storetime
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_note_events import NOTE_CODES, TIE_RANK, load_notes  # noqa: E402
from extract_concepts import AMBIGUOUS_SPANS, CUI_NAME_STOPLIST, CUI_STOPLIST  # noqa: E402

NEG_CODE = "CONCEPT//NEG"
SECTION_RANK = {"impression": 0, "discharge_diagnosis": 0, "findings": 1, "chief_complaint": 1,
                "full": 2, "hpi": 2}
K = ["__grp", "__nrank", "__nid", "__pos"]  # tie-break keys after (subject_id, time)


def load_concepts(path: Path) -> pl.DataFrame:
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"No concept parquet files under {path}")
    cols = ["note_id", "section", "span", "cui", "cui_name", "negated", "hypothetical", "family"]
    df = pl.concat([pl.read_parquet(f, columns=cols) for f in files]).with_row_index("__read")
    n0 = df.height
    # Re-apply the extractor's current filters, so outputs made before a filter was added are cleaned too.
    bad = (pl.col("span").str.strip_chars().str.to_lowercase().is_in(list(AMBIGUOUS_SPANS))
           | pl.col("cui").is_in(list(CUI_STOPLIST))
           | pl.col("cui_name").str.to_lowercase().is_in(list(CUI_NAME_STOPLIST)))
    n_bad = df.filter(bad).height
    df = df.filter(~bad & ~pl.col("hypothetical") & ~pl.col("family"))
    print(f"  {n0:,} concept mentions; {n_bad:,} removed by current filters; "
          f"{n0 - n_bad - df.height:,} hypothetical/family dropped")
    return df.drop("span")


def build_vocab(concepts, notes, train_subjects, vocab_size, min_notes) -> pl.DataFrame:
    train_notes = notes.join(train_subjects, on="subject_id", how="semi").select("note_id")
    df = (concepts.join(train_notes, on="note_id", how="semi")
          .group_by("cui").agg(pl.col("note_id").n_unique().alias("train_notes"),
                               pl.col("cui_name").first(), pl.col("negated").mean().alias("neg_share"))
          .filter(pl.col("train_notes") >= min_notes)
          .sort(["train_notes", "cui"], descending=[True, False]).head(vocab_size))
    return df


def select_note_concepts(concepts, vocab, max_per_note) -> pl.DataFrame:
    return (concepts.join(vocab.select("cui"), on="cui", how="semi")
            .with_columns(pl.col("section").replace_strict(SECTION_RANK, default=3, return_dtype=pl.Int8)
                          .alias("__sec"))
            .sort(["note_id", "__sec", "__read"])
            .unique(["note_id", "cui", "negated"], keep="first", maintain_order=True)
            .with_columns(pl.int_range(pl.len()).over("note_id").alias("__k"))
            .filter(pl.col("__k") < max_per_note)
            .select("note_id", "cui", "negated", "__k"))


def build_rows(notes, sel, schema) -> pl.DataFrame:
    """Marker row (pos 0) + concept rows (NEG before its concept), all at the note's time."""
    marker = notes.select("subject_id", "time", "hadm_id", "note_id",
                          pl.col("note_type").replace_strict(NOTE_CODES).alias("code"),
                          pl.lit(0, pl.Int32).alias("__pos"))
    c = sel.join(notes.select("note_id", "subject_id", "time", "hadm_id"), on="note_id", how="inner")
    concept = c.select("subject_id", "time", "hadm_id", "note_id",
                       ("CONCEPT//" + pl.col("cui")).alias("code"),
                       (pl.col("__k").cast(pl.Int32) * 2 + 2).alias("__pos"))
    neg = c.filter(pl.col("negated")).select("subject_id", "time", "hadm_id", "note_id",
                                             pl.lit(NEG_CODE).alias("code"),
                                             (pl.col("__k").cast(pl.Int32) * 2 + 1).alias("__pos"))
    rows = pl.concat([marker, concept, neg])
    rank = notes.select("note_id", pl.col("note_type").replace_strict(NOTE_CODES)
                        .replace_strict(TIE_RANK, return_dtype=pl.Int8).alias("__nrank"))
    rows = rows.join(rank, on="note_id").with_columns(pl.lit(1, pl.Int8).alias("__grp"),
                                                       pl.col("note_id").alias("__nid"))
    out = []
    for name, dtype in schema.items():
        out.append(pl.col(name).cast(dtype) if name in ("subject_id", "time", "code", "hadm_id")
                   else pl.lit(None, dtype=dtype).alias(name))
    return rows.select(*out, *K)


def merge_shard(shard, rows) -> pl.DataFrame:
    base = shard.with_columns(pl.lit(0, pl.Int8).alias("__grp"), pl.lit(0, pl.Int8).alias("__nrank"),
                              pl.lit(None, pl.Utf8).alias("__nid"), pl.lit(0, pl.Int32).alias("__pos"))
    return (pl.concat([base, rows.select(base.columns)])
            .sort(["subject_id", "time", *K], nulls_last=False, maintain_order=True)
            .drop(K))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meds-dir", type=Path, required=True)
    ap.add_argument("--notes", type=Path, required=True, help="note_availability.parquet (Step 2)")
    ap.add_argument("--concepts", type=Path, required=True, help="concept parquet file or folder (Step 4)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--placement", choices=["storetime", "charttime"], required=True)
    ap.add_argument("--note-types", default="RR,AR,DS")
    ap.add_argument("--charttime-types", default="",
                    help="with --placement storetime: comma-separated note types placed at charttime instead "
                         "(e.g. RR,AR for the hybrid variant C-h: radiology at chart time, discharge summaries at "
                         "store time)")
    ap.add_argument("--vocab-from", type=Path, default=None,
                    help="concept_vocab.csv of another variant, to use the same concept vocabulary")
    ap.add_argument("--vocab-size", type=int, default=1000)
    ap.add_argument("--min-notes", type=int, default=20, help="min train notes for a concept to enter the vocabulary")
    ap.add_argument("--max-per-note", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if a.out_dir.resolve() == a.meds_dir.resolve():
        raise SystemExit("--out-dir must differ from --meds-dir")
    if a.out_dir.exists():
        if not a.overwrite:
            raise SystemExit(f"{a.out_dir} exists; pass --overwrite")
        shutil.rmtree(a.out_dir)

    print("Loading notes and concepts...")
    types = a.note_types.split(",")
    chart_types = [t for t in a.charttime_types.split(",") if t]
    if chart_types and a.placement != "storetime":
        raise SystemExit("--charttime-types needs --placement storetime")
    if set(chart_types) - set(types):
        raise SystemExit(f"--charttime-types {chart_types} must be a subset of --note-types {types}")
    if not chart_types:
        notes = load_notes(a.notes, a.placement, types)
    else:
        store_types = [t for t in types if t not in chart_types]
        parts = [load_notes(a.notes, "charttime", chart_types)]
        if store_types:
            parts.insert(0, load_notes(a.notes, "storetime", store_types))
        notes = pl.concat(parts)
    placement = a.placement if not chart_types else f"storetime, charttime for {','.join(chart_types)}"
    print(f"  placement: {placement}; {notes.height:,} notes")
    concepts = load_concepts(a.concepts).join(notes.select("note_id"), on="note_id", how="semi")
    train_files = sorted((a.meds_dir / "data" / "train").glob("*.parquet"))
    if not train_files:
        raise SystemExit("No train split found: the vocabulary must come from train patients")
    train_subjects = (pl.scan_parquet(train_files).select(pl.col("subject_id").cast(notes.schema["subject_id"]))
                      .unique().collect())

    if a.vocab_from:
        vocab = pl.read_csv(a.vocab_from, schema_overrides={"cui": pl.Utf8})
        print(f"  vocabulary: {vocab.height:,} concepts, taken from {a.vocab_from}")
    else:
        vocab = build_vocab(concepts, notes, train_subjects, a.vocab_size, a.min_notes)
        print(f"  vocabulary: {vocab.height:,} concepts (from train notes, >= {a.min_notes} notes each)")
    sel = select_note_concepts(concepts, vocab, a.max_per_note)

    a.out_dir.mkdir(parents=True)
    vocab.write_csv(a.out_dir / "concept_vocab.csv")
    report = {"placement": placement, "vocab_from": str(a.vocab_from) if a.vocab_from else None, "vocab_size": vocab.height, "max_per_note": a.max_per_note,
              "min_notes": a.min_notes, "mentions_in_vocab_share":
              round(concepts.join(vocab.select("cui"), on="cui", how="semi").height / max(concepts.height, 1), 4),
              "splits": {}}
    for fp in sorted((a.meds_dir / "data").glob("*/*.parquet")):
        split = fp.parent.name
        shard = pl.read_parquet(fp)
        subj = shard.select(pl.col("subject_id").cast(notes.schema["subject_id"])).unique()
        n = notes.join(subj, on="subject_id", how="semi")
        rows = build_rows(n, sel.join(n.select("note_id"), on="note_id", how="semi"), shard.schema)
        merged = merge_shard(shard, rows)
        (a.out_dir / "data" / split).mkdir(parents=True, exist_ok=True)
        merged.write_parquet(a.out_dir / "data" / split / fp.name)
        s = report["splits"].setdefault(split, {"events_before": 0, "notes": 0, "concept_rows": 0, "neg_rows": 0})
        s["events_before"] += shard.height
        s["notes"] += n.height
        s["concept_rows"] += rows.filter(pl.col("code").str.starts_with("CONCEPT//") & (pl.col("code") != NEG_CODE)).height
        s["neg_rows"] += rows.filter(pl.col("code") == NEG_CODE).height
        print(f"  {split}/{fp.name}: {shard.height:,} events + {rows.height:,} note/concept rows")
    if (a.meds_dir / "metadata").exists():
        shutil.copytree(a.meds_dir / "metadata", a.out_dir / "metadata")
    (a.out_dir / "concept_events_report.json").write_text(json.dumps(report, indent=2))

    print("\nSummary (shareable: counts only)")
    print(f"  vocabulary {vocab.height:,} concepts; {report['mentions_in_vocab_share']:.1%} of mentions are in it")
    for split, s in report["splits"].items():
        added = s["notes"] + s["concept_rows"] + s["neg_rows"]
        print(f"  {split}: {s['notes']:,} notes, {s['concept_rows'] / max(s['notes'], 1):.1f} concepts/note, "
              f"{s['neg_rows']:,} NEG rows, +{added / max(s['events_before'], 1):.1%} events")
    print(f"Wrote {a.out_dir}/ (concept_vocab.csv, concept_events_report.json)")


if __name__ == "__main__":
    main()
