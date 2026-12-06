#!/usr/bin/env python
"""Step 3 check - look at where note tokens landed in tokenized ETHOS timelines.

Prints how many NOTE// tokens each tokenized split holds and decodes a few
windows of the timeline around note tokens, with their timestamps, so you can
see the note sitting between the events it should sit between.

Usage (repo root, ethos env):
  python scripts/notes/inspect_note_tokens.py data/tokenized_datasets/demo_ed_notes_s/train
  python scripts/notes/inspect_note_tokens.py data/tokenized_datasets/demo_ed_notes_s/test \
      --compare data/tokenized_datasets/demo_ed/test --examples 3 --window 6
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from safetensors.numpy import load_file

EPOCH = datetime(1970, 1, 1)


def load_split(tok_dir: Path):
    vocab_fps = list(tok_dir.glob("vocab_t*.csv"))
    if len(vocab_fps) != 1:
        raise SystemExit(f"Expected one vocab_t*.csv in {tok_dir}, found {len(vocab_fps)}")
    vocab = pl.read_csv(vocab_fps[0], has_header=False).to_series(0).to_list()
    shards = sorted(tok_dir.glob("[0-9]*.safetensors"))
    if not shards:
        raise SystemExit(f"No [0-9]*.safetensors in {tok_dir}")
    data = [load_file(fp) for fp in shards]
    return vocab, data


def fmt_time(us: int) -> str:
    return (EPOCH + timedelta(microseconds=int(us))).strftime("%Y-%m-%d %H:%M")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tokenized_dir", type=Path)
    ap.add_argument("--compare", type=Path, help="tokenized dir of the same split without notes")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--window", type=int, default=6, help="tokens shown before and after the note")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vocab, data = load_split(args.tokenized_dir)
    note_ids = {i for i, w in enumerate(vocab) if w.startswith("NOTE//")}
    print(f"Vocabulary: {len(vocab):,} tokens, of which note tokens: "
          f"{sorted(vocab[i] for i in note_ids) or 'none'}")

    total, counts, hits = 0, Counter(), []
    for s, shard in enumerate(data):
        tokens = shard["tokens"]
        total += tokens.size
        idx = np.flatnonzero(np.isin(tokens, list(note_ids))) if note_ids else np.array([], dtype=int)
        counts.update(vocab[t] for t in tokens[idx])
        hits.extend((s, int(i)) for i in idx)

    n_notes = sum(counts.values())
    print(f"Tokens: {total:,}  |  note tokens: {n_notes:,} ({n_notes / max(total, 1) * 100:.2f}%)")
    for code, n in sorted(counts.items()):
        print(f"  {code}: {n:,}")

    if args.compare:
        _, base = load_split(args.compare)
        base_total = sum(sh["tokens"].size for sh in base)
        print(f"Baseline without notes: {base_total:,} tokens  ->  +{total - base_total:,} "
              f"(note tokens plus any extra time-interval tokens)")

    if not hits:
        print("\nNo note tokens found. Was the tokenizer run on the note-augmented MEDS directory?")
        return

    random.seed(args.seed)
    for s, i in random.sample(hits, min(args.examples, len(hits))):
        shard = data[s]
        offsets = shard["patient_offsets"]
        p = int(np.searchsorted(offsets, i, side="right") - 1)
        start = int(offsets[p])
        end = int(offsets[p + 1]) if p + 1 < offsets.size else shard["tokens"].size
        lo, hi = max(start, i - args.window), min(end, i + args.window + 1)
        print(f"\nPatient {int(shard['patient_ids'][p])}, token {i - start} of {end - start}:")
        for j in range(lo, hi):
            mark = ">>" if j == i else "  "
            print(f"  {mark} {fmt_time(shard['times'][j])}  {vocab[int(shard['tokens'][j])]}")


if __name__ == "__main__":
    main()
