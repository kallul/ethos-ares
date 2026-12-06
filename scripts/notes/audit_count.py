#!/usr/bin/env python
"""Count the manual audit of concept extraction. Prints totals only (no note text), safe to share.

    python scripts/notes/audit_count.py data/notes/concepts_pilot/audit.csv
"""
import sys

import polars as pl

fp = sys.argv[1] if len(sys.argv) > 1 else "data/notes/concepts_pilot/audit.csv"
d = pl.read_csv(fp, infer_schema_length=0)
for col in ("concept_ok_y_n", "negation_ok_y_n"):
    d = d.with_columns(pl.col(col).fill_null("").str.strip_chars().str.to_lowercase().str.slice(0, 1))
done = d.filter(pl.col("concept_ok_y_n").is_in(["y", "n"]))
print(f"Rows reviewed: {done.height} of {d.height}")
if done.height == 0:
    sys.exit("No rows marked yet: put y or n in concept_ok_y_n (and negation_ok_y_n) and save as CSV.")


def line(frame, col, label):
    f = frame.filter(pl.col(col).is_in(["y", "n"]))
    y = (f[col] == "y").sum()
    return f"{label}: {y}/{f.height} = {y / max(f.height, 1):.0%}"


print(line(done, "concept_ok_y_n", "Concept precision (all)"))
print(line(done, "negation_ok_y_n", "Negation flag correct (all)"))
for t in sorted(done["note_type"].unique()):
    sub = done.filter(pl.col("note_type") == t)
    print(f"  {t}: " + line(sub, "concept_ok_y_n", "concept") + " | " + line(sub, "negation_ok_y_n", "negation"))
neg = done.filter(pl.col("negated").str.to_lowercase() == "true")
if neg.height:
    print(line(neg, "negation_ok_y_n", "Negation correct among mentions flagged negated"))
