#!/usr/bin/env python
"""Step 4 - Extract clinical concepts from MIMIC-IV-Note (pilot and full run).

Run in the `notes-nlp` conda env (Python 3.11, spaCy 3.7, scispaCy, medspaCy).

Pipeline per note:
  1. Section split (rule-based, MIMIC headers). Kept sections:
       radiology report/addendum : IMPRESSION, FINDINGS (fallback: whole note)
       discharge summary         : Chief Complaint, History of Present Illness,
                                   Discharge Diagnosis
  2. scispaCy en_core_sci_sm NER  ->  UMLS linking (scispaCy EntityLinker, top-1 CUI,
     score >= --link-threshold)
  3. medspaCy ConText: negated / uncertain / historical / hypothetical / family flags
  4. Keep clinically relevant UMLS semantic types (KEEP_TUIS)

PRIVACY: note text never leaves this machine. Outputs:
  <out>/concepts.parquet   one row per concept mention (no free text except the matched span)
  <out>/report.md          counts, speed and UMLS concept names only  -> safe to share
  <out>/audit.csv          text snippets for YOUR manual review       -> never share

Pilot (default: 400 RR + 100 AR + 500 DS sampled at random):
  python scripts/notes/extract_concepts.py \
      --note-dir ~/PhD_ULisboa/"Clinical Datasets"/MIMIC/mimic-iv-note-2.2/note \
      --out-dir data/notes/concepts_pilot

Full run, split across K terminals (shard i = 0..K-1):
  python scripts/notes/extract_concepts.py --note-dir ... --out-dir data/notes/concepts \
      --all --num-shards 4 --shard 0

The first run downloads the scispaCy UMLS linker index (~1 GB) into ~/.scispacy.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import random
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import polars as pl

csv.field_size_limit(sys.maxsize)

# ----------------------------------------------------------------------------- #
# Sections
# ----------------------------------------------------------------------------- #
TARGET_SECTIONS = {
    "RR": ["impression", "findings"],
    "AR": ["impression", "findings"],
    "DS": ["chief_complaint", "hpi", "discharge_diagnosis"],
}
# Known MIMIC headers (lower-case prefix -> canonical name). Lines whose header is NOT in
# this list are treated as content, so sub-labels such as "Primary:" inside a section
# do not cut it.
HEADER_PREFIXES = [
    ("impression", "impression"), ("conclusion", "impression"),
    ("findings", "findings"),
    ("chief complaint", "chief_complaint"),
    ("history of present illness", "hpi"),
    ("discharge diagnos", "discharge_diagnosis"), ("final diagnos", "discharge_diagnosis"),
    # non-target headers that end a section
    ("examination", "other"), ("indication", "other"), ("technique", "other"),
    ("comparison", "other"), ("history", "other"), ("clinical information", "other"),
    ("reason for exam", "other"), ("wet read", "other"), ("recommendation", "other"),
    ("notification", "other"), ("procedure", "other"), ("allergies", "other"),
    ("attending", "other"), ("service", "other"), ("major surgical", "other"),
    ("past medical history", "other"), ("social history", "other"),
    ("family history", "other"), ("physical exam", "other"), ("pertinent results", "other"),
    ("brief hospital course", "other"), ("medications on admission", "other"),
    ("discharge medications", "other"), ("discharge disposition", "other"),
    ("discharge condition", "other"), ("discharge instructions", "other"),
    ("followup instructions", "other"), ("facility", "other"), ("addendum", "other"),
]
HEADER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z /&()\-]{2,60}):\s*(.*)$")
MAX_SECTION_CHARS = 3000


def canonical_header(raw: str) -> str | None:
    key = raw.strip().lower()
    for prefix, name in HEADER_PREFIXES:
        if key.startswith(prefix):
            return name
    return None


def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = HEADER_RE.match(line)
        name = canonical_header(m.group(1)) if m else None
        if name is not None:
            current = name
            sections.setdefault(current, [])
            if m.group(2).strip():
                sections[current].append(m.group(2))
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if k != "other"}


def note_segments(note_type: str, text: str) -> list[tuple[str, str]]:
    secs = split_sections(text)
    out = [(s, secs[s][:MAX_SECTION_CHARS]) for s in TARGET_SECTIONS[note_type] if secs.get(s)]
    if not out and note_type in ("RR", "AR"):
        out = [("full", text.strip()[:MAX_SECTION_CHARS])]  # short reports/addenda without headers
    return out


# ----------------------------------------------------------------------------- #
# Semantic types kept (UMLS TUIs)
# ----------------------------------------------------------------------------- #
KEEP_TUIS = {
    "T047": "Disease or Syndrome", "T046": "Pathologic Function", "T184": "Sign or Symptom",
    "T033": "Finding", "T191": "Neoplastic Process", "T037": "Injury or Poisoning",
    "T019": "Congenital Abnormality", "T020": "Acquired Abnormality",
    "T190": "Anatomical Abnormality", "T048": "Mental or Behavioral Dysfunction",
    "T049": "Cell or Molecular Dysfunction", "T034": "Laboratory or Test Result",
    "T060": "Diagnostic Procedure", "T061": "Therapeutic or Preventive Procedure",
}


# ----------------------------------------------------------------------------- #
# NLP pipeline (kept in one place so tests can substitute a stub)
# ----------------------------------------------------------------------------- #
def build_pipeline(link_threshold: float):
    """Return (nlp, lookup) where lookup(span) -> (cui, name, tuis, score) or None."""
    import logging

    import medspacy  # noqa: F401  (registers medspacy_context)
    import spacy
    from scispacy.linking import EntityLinker  # noqa: F401  (registers scispacy_linker)

    logging.getLogger("PyRuSH").setLevel(logging.WARNING)
    try:
        from loguru import logger as _lg
        _lg.remove()
    except Exception:
        pass

    nlp = spacy.load("en_core_sci_sm", exclude=["lemmatizer"])
    nlp.add_pipe("scispacy_linker", config={
        "linker_name": "umls", "resolve_abbreviations": False,
        "threshold": link_threshold, "max_entities_per_mention": 1,
    })
    nlp.add_pipe("medspacy_context")
    kb = nlp.get_pipe("scispacy_linker").kb

    def lookup(span):
        if not span._.kb_ents:
            return None
        cui, score = span._.kb_ents[0]
        ent = kb.cui_to_entity[cui]
        return cui, ent.canonical_name, list(ent.types), float(score)

    return nlp, lookup


# ----------------------------------------------------------------------------- #
# Reading notes
# ----------------------------------------------------------------------------- #
NOTE_FILES = {"radiology.csv.gz": ("RR", "AR"), "discharge.csv.gz": ("DS",)}
COLS = ["note_id", "subject_id", "hadm_id", "note_type", "text"]


def iter_notes(note_dir: Path):
    for fn in NOTE_FILES:
        with gzip.open(note_dir / fn, "rt", newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            h = next(r)
            idx = [h.index(c) for c in COLS]
            for row in r:
                yield dict(zip(COLS, (row[i] for i in idx)))


def sample_notes(note_dir: Path, quotas: dict[str, int], seed: int) -> list[dict]:
    """Reservoir sample per note type in one streaming pass."""
    rng = random.Random(seed)
    res: dict[str, list[dict]] = {t: [] for t in quotas}
    seen = Counter()
    for note in iter_notes(note_dir):
        t = note["note_type"]
        if t not in quotas:
            continue
        seen[t] += 1
        if len(res[t]) < quotas[t]:
            res[t].append(note)
        else:
            j = rng.randrange(seen[t])
            if j < quotas[t]:
                res[t][j] = note
    return [n for t in quotas for n in res[t]]


def in_shard(note_id: str, shard: int, num_shards: int) -> bool:
    return zlib.crc32(note_id.encode()) % num_shards == shard


# ----------------------------------------------------------------------------- #
# Extraction
# ----------------------------------------------------------------------------- #
def extract(notes, nlp, lookup, batch_size: int, audit_rate: float, seed: int, progress_every: int):
    rng = random.Random(seed)
    rows, audit, stats = [], [], Counter()
    seg_meta, seg_text = [], []

    def flush():
        for (note, section), doc in zip(seg_meta, nlp.pipe(seg_text, batch_size=batch_size)):
            for ent in doc.ents:
                stats["mentions_all"] += 1
                hit = lookup(ent)
                if hit is None:
                    continue
                cui, name, tuis, score = hit
                stats["mentions_linked"] += 1
                kept = [t for t in tuis if t in KEEP_TUIS]
                if not kept:
                    continue
                rec = dict(
                    note_id=note["note_id"], subject_id=int(note["subject_id"]),
                    hadm_id=int(float(note["hadm_id"])) if note["hadm_id"] else None,
                    note_type=note["note_type"], section=section, span=ent.text,
                    cui=cui, cui_name=name, tui=kept[0], link_score=round(score, 3),
                    negated=bool(ent._.is_negated), uncertain=bool(ent._.is_uncertain),
                    historical=bool(ent._.is_historical),
                    hypothetical=bool(ent._.is_hypothetical), family=bool(ent._.is_family),
                )
                rows.append(rec)
                if rng.random() < audit_rate:
                    audit.append({**{k: rec[k] for k in ("note_id", "note_type", "section", "span",
                                                         "cui", "cui_name", "negated")},
                                  "sentence": ent.sent.text.replace("\n", " ")[:300],
                                  "concept_ok_y_n": "", "negation_ok_y_n": ""})
        seg_meta.clear()
        seg_text.clear()

    t0 = time.time()
    for i, note in enumerate(notes, 1):
        stats[f"notes_{note['note_type']}"] += 1
        segs = note_segments(note["note_type"], note["text"])
        if not segs:
            stats[f"no_section_{note['note_type']}"] += 1
        for section, text in segs:
            seg_meta.append((note, section))
            seg_text.append(text)
        if len(seg_text) >= batch_size * 4:
            flush()
        if progress_every and i % progress_every == 0:
            print(f"  {i:,} notes, {len(rows):,} concepts, {i / (time.time() - t0):.1f} notes/s", flush=True)
    flush()
    stats["seconds"] = time.time() - t0
    stats["notes"] = sum(v for k, v in stats.items() if k.startswith("notes_"))
    return rows, audit, stats


# ----------------------------------------------------------------------------- #
# Report (no note text)
# ----------------------------------------------------------------------------- #
TOTAL_NOTES = 2_653_148  # MIMIC-IV-Note 2.2, from Step 2


def write_report(df: pl.DataFrame, stats: Counter, out: Path, args) -> str:
    n = max(stats["notes"], 1)
    rate = stats["notes"] / max(stats["seconds"], 1e-9)
    lines = [
        "# Concept extraction report (shareable: no note text)", "",
        f"Mode: {'full run shard ' + str(args.shard) + '/' + str(args.num_shards) if args.all else 'pilot'}"
        f"  |  link threshold {args.link_threshold}",
        f"Notes processed: {stats['notes']:,} ({', '.join(f'{k[6:]} {v:,}' for k, v in stats.items() if k.startswith('notes_'))})",
        f"Notes with no target section: {', '.join(f'{k[11:]} {v:,}' for k, v in stats.items() if k.startswith('no_section_')) or 'none'}",
        f"Speed: {rate:.1f} notes/s  ->  full corpus of {TOTAL_NOTES:,} notes ~ {TOTAL_NOTES / max(rate, 1e-9) / 3600:.1f} h on one process",
        f"Entity mentions: {stats['mentions_all']:,} found, {stats['mentions_linked']:,} linked to UMLS, "
        f"{df.height:,} kept after semantic-type filter",
        "",
    ]
    if df.height:
        per_note = (df.group_by("note_type", "note_id").len()
                    .group_by("note_type").agg(pl.col("len").median().alias("median"),
                                               pl.col("len").quantile(0.9).alias("p90"),
                                               pl.len().alias("notes_with_concepts"))
                    .sort("note_type"))
        lines += ["## Kept concepts per note", "| Note type | Notes with >=1 | Median | p90 |", "| --- | --- | --- | --- |"]
        for t, med, p90, k in per_note.select("note_type", "median", "p90", "notes_with_concepts").iter_rows():
            lines.append(f"| {t} | {k:,} of {stats['notes_' + t]:,} | {med:.0f} | {p90:.0f} |")
        by_sec = df.group_by("note_type", "section").len().sort("note_type", "section")
        lines += ["", "## Mentions by section", "| Note type | Section | Mentions |", "| --- | --- | --- |"]
        lines += [f"| {t} | {s} | {c:,} |" for t, s, c in by_sec.iter_rows()]
        flags = df.select(*(pl.col(c).mean().round(3).alias(c) for c in ("negated", "uncertain", "historical", "hypothetical", "family")))
        lines += ["", "## Assertion flags (share of kept mentions)",
                  "  ".join(f"{c}: {flags[c][0]:.1%}" for c in flags.columns)]
        tuis = df.group_by("tui").len().sort("len", descending=True)
        lines += ["", "## Semantic types", "| TUI | Type | Mentions |", "| --- | --- | --- |"]
        lines += [f"| {t} | {KEEP_TUIS.get(t, '')} | {c:,} |" for t, c in tuis.iter_rows()]
        top = (df.group_by("cui", "cui_name").agg(pl.len().alias("n"), pl.col("negated").mean().alias("neg"))
               .sort("n", descending=True).head(40))
        lines += ["", f"## Top 40 of {df['cui'].n_unique():,} distinct concepts",
                  "| CUI | UMLS name | Mentions | Negated |", "| --- | --- | --- | --- |"]
        lines += [f"| {c} | {nm} | {k:,} | {ng:.0%} |" for c, nm, k, ng in top.iter_rows()]
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report)
    return report


# ----------------------------------------------------------------------------- #
def parse_quotas(s: str) -> dict[str, int]:
    q = {k: int(v) for k, v in (p.split("=") for p in s.split(","))}
    bad = set(q) - set(TARGET_SECTIONS)
    if bad:
        raise SystemExit(f"Unknown note types in --sample: {bad}")
    return q


def main(argv=None, pipeline_builder=build_pipeline) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sample", default="RR=400,AR=100,DS=500", help="pilot quotas per note type")
    ap.add_argument("--all", action="store_true", help="process every note (full run)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--link-threshold", type=float, default=0.85)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--audit-rate", type=float, default=None, help="share of mentions copied to audit.csv")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    note_dir = args.note_dir.expanduser()
    out = args.out_dir if not args.all else args.out_dir / f"shard_{args.shard:02d}_of_{args.num_shards:02d}"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading NLP pipeline (first run downloads the UMLS linker, ~1 GB)...", flush=True)
    nlp, lookup = pipeline_builder(args.link_threshold)

    if args.all:
        notes = (n for n in iter_notes(note_dir) if in_shard(n["note_id"], args.shard, args.num_shards))
        audit_rate = args.audit_rate if args.audit_rate is not None else 0.0
        progress = 5000
    else:
        quotas = parse_quotas(args.sample)
        print(f"Sampling pilot notes {quotas} (one pass over the files)...", flush=True)
        notes = sample_notes(note_dir, quotas, args.seed)
        audit_rate = args.audit_rate if args.audit_rate is not None else 0.03
        progress = 200

    print("Extracting...", flush=True)
    rows, audit, stats = extract(notes, nlp, lookup, args.batch_size, audit_rate, args.seed, progress)

    schema = {"note_id": pl.Utf8, "subject_id": pl.Int64, "hadm_id": pl.Int64, "note_type": pl.Utf8,
              "section": pl.Utf8, "span": pl.Utf8, "cui": pl.Utf8, "cui_name": pl.Utf8, "tui": pl.Utf8,
              "link_score": pl.Float64, "negated": pl.Boolean, "uncertain": pl.Boolean, "historical": pl.Boolean,
              "hypothetical": pl.Boolean, "family": pl.Boolean}
    df = pl.DataFrame(rows, schema=schema)
    df.write_parquet(out / "concepts.parquet")
    if audit:
        pl.DataFrame(audit).write_csv(out / "audit.csv")

    report = write_report(df, stats, out, args)
    print("\n" + report)
    print(f"Wrote {out}/concepts.parquet, report.md" + (", audit.csv (local only: contains note text)" if audit else ""))


if __name__ == "__main__":
    main()
