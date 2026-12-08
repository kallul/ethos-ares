#!/usr/bin/env python
"""Review the concept audit one row at a time in the terminal (runs locally; note text stays on this Mac).

    python scripts/notes/audit_review.py                      # default file, target 100 rows
    python scripts/notes/audit_review.py path/to/audit.csv --target 100

For each row you see the sentence (extracted words in [[double brackets]]), the UMLS concept and the
negated flag, then answer two questions with y / n:
  1. Concept correct?  Is the UMLS concept the right meaning of the bracketed words?
  2. Negation correct? Is the negated flag right for this sentence?
Other keys:  s = skip row,  b = back one row,  q = save and quit.
Answers are saved after every row, so you can stop and resume any time. Standard library only.
"""
import argparse
import csv
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default="data/notes/concepts_pilot/audit.csv")
ap.add_argument("--target", type=int, default=100)
args = ap.parse_args()

with open(args.path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
fields = list(rows[0].keys())
for col in ("concept_ok_y_n", "negation_ok_y_n"):
    if col not in fields:
        fields.append(col)
        for r in rows:
            r[col] = ""


def save():
    tmp = args.path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, args.path)


def done(r):
    return r["concept_ok_y_n"] in ("y", "n") and r["negation_ok_y_n"] in ("y", "n")


def ask(prompt):
    while True:
        a = input(prompt).strip().lower()[:1]
        if a in ("y", "n", "s", "b", "q"):
            return a
        print("   please type y, n, s (skip), b (back) or q (quit)")


def highlight(sentence, span):
    i = sentence.lower().find(span.lower())
    return sentence if i < 0 else sentence[:i] + "[[" + sentence[i:i + len(span)] + "]]" + sentence[i + len(span):]


B, R = ("\033[1m", "\033[0m") if sys.stdout.isatty() else ("", "")
i = 0
history = []
while i < len(rows):
    n_done = sum(done(r) for r in rows)
    if n_done >= args.target:
        print(f"\nTarget reached: {n_done} rows reviewed.")
        break
    r = rows[i]
    if done(r):
        i += 1
        continue
    os.system("clear")
    print(f"Row {i + 1} of {len(rows)}   |   reviewed {n_done}/{args.target}   |   {r['note_type']} / {r['section']}\n")
    print(highlight(r["sentence"], r["span"]), "\n")
    print(f"  Words:    {B}{r['span']}{R}")
    print(f"  Concept:  {B}{r['cui_name']}{R}  ({r['cui']})")
    print(f"  Negated:  {B}{r['negated']}{R}\n")
    a = ask("1. Concept correct? [y/n, s skip, b back, q quit] ")
    if a == "q":
        break
    if a == "s":
        i += 1
        continue
    if a == "b":
        if history:
            j = history.pop()
            rows[j]["concept_ok_y_n"] = rows[j]["negation_ok_y_n"] = ""
            save()
            i = j
        continue
    b = ask(f"2. Negated = {r['negated']}: correct for this sentence? [y/n] ")
    if b in ("q",):
        break
    if b not in ("y", "n"):
        continue
    r["concept_ok_y_n"], r["negation_ok_y_n"] = a, b
    save()
    history.append(i)
    i += 1

save()
n_done = sum(done(r) for r in rows)
print(f"\nSaved {args.path}: {n_done} rows reviewed.")
if n_done:
    c = sum(r["concept_ok_y_n"] == "y" for r in rows if done(r))
    g = sum(r["negation_ok_y_n"] == "y" for r in rows if done(r))
    print(f"Concept precision: {c}/{n_done} = {c / n_done:.0%}")
    print(f"Negation correct:  {g}/{n_done} = {g / n_done:.0%}")
    print("Paste these two lines (not the file) to Claude. For a breakdown by note type, run audit_count.py.")
