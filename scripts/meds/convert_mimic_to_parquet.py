#!/usr/bin/env python
"""Convert MIMIC-IV *.csv.gz tables to Parquet next to the originals, with low memory.

Why: MEDS_transforms reads .csv.gz by decompressing the whole table into memory in every worker
(chartevents ~30-40 GB each), which froze lima and tamega. It prefers .parquet when both exist,
and scans Parquet lazily, so after this conversion shard_events runs in little memory.

How: each table is gunzipped to a temporary CSV, streamed to Parquet with polars (sink_parquet),
and renamed into place only when complete, so a crash never leaves a half-written .parquet.
Column types are inferred from the whole file, as MEDS_transforms does for CSV
(infer_schema_length=None); timestamps stay strings, exactly as when reading the CSV.

Usage (ethos env, from the repo root):
  python scripts/meds/convert_mimic_to_parquet.py \
      /path/datasets/mimic-iv-2.2/hosp /path/datasets/mimic-iv-2.2/icu /path/datasets/mimic-iv-ed-2.2/ed \
      --jobs 4 --tmp-dir /path/cache/tmp
Re-running skips tables whose .parquet already exists.
"""
import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def convert(gz: Path, tmp_dir: Path) -> str:
    import polars as pl

    out = gz.with_name(gz.name[: -len(".csv.gz")] + ".parquet")
    if out.exists():
        return f"skip   {gz.parent.name}/{out.name} (exists)"
    t0 = time.time()
    tmp_csv = tmp_dir / f"{gz.parent.name}__{gz.name[:-3]}"
    tmp_pq = out.with_name(out.name + ".partial")
    unzip = ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]
    try:
        with open(tmp_csv, "wb") as f:
            subprocess.run([*unzip, str(gz)], stdout=f, check=True)
        lf = pl.scan_csv(tmp_csv, infer_schema_length=None, low_memory=True)
        lf.sink_parquet(tmp_pq, compression="zstd", row_group_size=500_000)
        rows = pl.scan_parquet(tmp_pq).select(pl.len()).collect().item()
        os.replace(tmp_pq, out)
    finally:
        tmp_csv.unlink(missing_ok=True)
        tmp_pq.unlink(missing_ok=True)
    return f"done   {gz.parent.name}/{out.name}: {rows:,} rows in {(time.time() - t0) / 60:.1f} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="folders holding MIMIC *.csv.gz tables")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tmp-dir", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")))
    a = ap.parse_args()
    a.tmp_dir.mkdir(parents=True, exist_ok=True)

    files = sorted({p.resolve() for d in a.dirs for p in d.glob("*.csv.gz")},
                   key=lambda p: p.stat().st_size, reverse=True)   # biggest first
    need_gb = 15 * files[0].stat().st_size / 1e9 if files else 0
    free_gb = shutil.disk_usage(a.tmp_dir).free / 1e9
    print(f"{len(files)} tables, {sum(p.stat().st_size for p in files) / 1e9:.1f} GB compressed; "
          f"temp dir {a.tmp_dir} has {free_gb:.0f} GB free (largest table needs ~{need_gb:.0f} GB)", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(convert, p, a.tmp_dir): p for p in files}
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # keep going; report at the end
                print(f"FAILED {futs[fut].name}: {e!r}", flush=True)
    print("ALL CONVERSIONS FINISHED", flush=True)


if __name__ == "__main__":
    main()
