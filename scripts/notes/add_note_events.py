#!/usr/bin/env python
"""Step 3 - Add note events to a MEDS cohort, placed by availability or by charttime.

Reads the note availability table from Step 2 and writes a copy of a MEDS cohort
in which every note becomes one extra event row:

    NOTE//RADIOLOGY            radiology report (RR)
    NOTE//RADIOLOGY_ADDENDUM   radiology addendum (AR)
    NOTE//DISCHARGE            discharge summary (DS)

Placement:
    --placement storetime   time = avail_time = max(charttime, storetime)   (availability-aware, "-s")
    --placement charttime   time = charttime                                (leaky comparison, "-c")

Each code becomes exactly one ETHOS token: the tokenizer passes unknown prefixes
through unchanged, and inject_time_intervals adds the time-gap tokens around it.
Rows keep the cohort's schema, and at equal timestamps a note is placed after the
existing events (so a summary stored at the discharge minute follows the discharge).

The original cohort is never modified. Output layout mirrors the input:
    <out-dir>/data/<split>/<shard>.parquet  (+ metadata/ copied if present)

Usage (repo root, ethos env):
  python scripts/notes/add_note_events.py \
      --meds-dir data/demo-meds-ed \
      --notes data/notes/note_availability.parquet \
      --out-dir data/demo-meds-ed-notes-s --placement storetime

Step 4 (concept tokens) will reuse build_note_rows() and add concept rows after
each marker.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import polars as pl

NOTE_CODES = {
    "RR": "NOTE//RADIOLOGY",
    "AR": "NOTE//RADIOLOGY_ADDENDUM",
    "DS": "NOTE//DISCHARGE",
}
ORDER_COL = "__order"  # breaks ties at equal timestamps: original events first, then notes
# At the same timestamp a report precedes its addendum, and both precede a discharge summary.
TIE_RANK = {"NOTE//RADIOLOGY": 1, "NOTE//RADIOLOGY_ADDENDUM": 2, "NOTE//DISCHARGE": 3}


def load_notes(notes_fp: Path, placement: str, note_types: list[str]) -> pl.DataFrame:
    time_col = {"storetime": "avail_time", "charttime": "charttime"}[placement]
    notes = (
        pl.read_parquet(notes_fp, columns=["note_id", "subject_id", "hadm_id", "note_type", time_col])
        .filter(pl.col("note_type").is_in(note_types))
        .rename({time_col: "time"})
    )
    n_null = notes["time"].null_count()
    if n_null:
        print(f"  dropping {n_null:,} notes without a {time_col} (never treated as available)")
    return notes.filter(pl.col("time").is_not_null())


def build_note_rows(notes: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    """Turn notes into rows with exactly the MEDS cohort's schema."""
    rows = notes.select(
        pl.col("subject_id").cast(schema["subject_id"]),
        pl.col("time").cast(schema["time"]),
        pl.col("note_type").replace_strict(NOTE_CODES).alias("code"),
        pl.col("hadm_id"),
    )
    cols = []
    for name, dtype in schema.items():
        if name in rows.columns:
            cols.append(pl.col(name).cast(dtype))
        else:
            cols.append(pl.lit(None, dtype=dtype).alias(name))
    return rows.select(cols)


def add_notes_to_shard(shard: pl.DataFrame, notes: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    subjects = shard.select(pl.col("subject_id").cast(notes.schema["subject_id"])).unique()
    shard_notes = notes.join(subjects, on="subject_id", how="semi")
    if shard_notes.height == 0:
        return shard, 0
    note_rows = build_note_rows(shard_notes, shard.schema)
    merged = (
        pl.concat(
            [shard.with_columns(pl.lit(0, pl.Int8).alias(ORDER_COL)),
             note_rows.with_columns(pl.col("code").replace_strict(TIE_RANK, return_dtype=pl.Int8).alias(ORDER_COL))],
            how="vertical",
        )
        # static rows (time = null) stay first; stable sort keeps the original event order
        .sort(["subject_id", "time", ORDER_COL], nulls_last=False, maintain_order=True)
        .drop(ORDER_COL)
    )
    return merged, note_rows.height


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meds-dir", type=Path, required=True, help="MEDS cohort dir containing data/<split>/*.parquet")
    ap.add_argument("--notes", type=Path, required=True, help="note_availability.parquet from Step 2")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--placement", choices=["storetime", "charttime"], required=True)
    ap.add_argument("--note-types", default="RR,AR,DS", help="comma-separated subset of RR,AR,DS")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    note_types = args.note_types.split(",")
    unknown = set(note_types) - set(NOTE_CODES)
    if unknown:
        raise SystemExit(f"Unknown note types: {unknown}")
    if args.out_dir.resolve() == args.meds_dir.resolve():
        raise SystemExit("--out-dir must differ from --meds-dir; the original cohort is never modified.")
    if args.out_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.out_dir} exists; pass --overwrite to replace it.")
        shutil.rmtree(args.out_dir)

    print(f"Loading notes ({args.placement}, types {note_types})...")
    notes = load_notes(args.notes, args.placement, note_types)

    shards = sorted((args.meds_dir / "data").glob("*/*.parquet"))
    if not shards:
        raise SystemExit(f"No shards found under {args.meds_dir / 'data'}")

    report = {"placement": args.placement, "note_types": note_types, "splits": {}}
    for fp in shards:
        split = fp.parent.name
        shard = pl.read_parquet(fp)
        merged, n_added = add_notes_to_shard(shard, notes)
        out_fp = args.out_dir / "data" / split / fp.name
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        merged.write_parquet(out_fp)

        counts = (
            merged.filter(pl.col("code").str.starts_with("NOTE//"))
            .group_by("code").len().sort("code")
        )
        s = report["splits"].setdefault(split, {"shards": 0, "subjects": 0, "events_before": 0,
                                                "notes_added": 0, "by_code": {}})
        s["shards"] += 1
        s["subjects"] += shard["subject_id"].n_unique()
        s["events_before"] += shard.height
        s["notes_added"] += n_added
        for code, n in counts.iter_rows():
            s["by_code"][code] = s["by_code"].get(code, 0) + n
        print(f"  {split}/{fp.name}: {shard.height:,} events + {n_added:,} notes")

    if (args.meds_dir / "metadata").exists():
        shutil.copytree(args.meds_dir / "metadata", args.out_dir / "metadata")
    (args.out_dir / "note_events_report.json").write_text(json.dumps(report, indent=2))

    # The ETHOS tokenizer builds its vocabulary from the training split and crashes at the
    # tensorize step on any code it has never seen, so every note code must occur in train.
    train_codes = set(report["splits"].get("train", {}).get("by_code", {}))
    for split, s in report["splits"].items():
        missing = set(s["by_code"]) - train_codes
        if split != "train" and missing:
            print(f"\nWARNING: {split} contains {sorted(missing)} but train does not. Tokenizing "
                  f"{split} with the train vocabulary will fail. Rerun with --note-types "
                  f"excluding those types (likely only on small cohorts such as the demo).")

    print("\nSummary")
    for split, s in report["splits"].items():
        share = s["notes_added"] / max(s["events_before"], 1) * 100
        print(f"  {split}: {s['subjects']:,} subjects, {s['notes_added']:,} notes added "
              f"({share:.2f}% of events) {s['by_code']}")
    print(f"\nWrote {args.out_dir}/ (report: note_events_report.json)")


if __name__ == "__main__":
    main()
