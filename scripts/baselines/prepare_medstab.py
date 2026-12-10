#!/usr/bin/env python
"""Prepare MEDS-Tab (tabular XGBoost) baselines on the same cohort, tasks and test patients as ETHOS.

Two outputs, both built without copying the MEDS data:

1) A MEDS-Tab "view" per timeline variant (B0, M-s, C-s, C-c, ...): symlinks to the variant's MEDS
   shards, laid out as MEDS-Tab expects:
       train/<k>   = original train shards, except those listed in --tuning-shards
       tuning/<k>  = the --tuning-shards train shards (validation for XGBoost)
       held_out/<k>= original test shards (the ETHOS test patients)
   plus metadata/subject_splits.parquet, codes.parquet and dataset.json.

2) Task labels (subject_id, prediction_time, boolean_value), one parquet per view shard, defined as in
   ETHOS-ARES from the structured events (identical for every variant):
       hospital_mortality_L{h}  death before hospital discharge, predicted h hours after admission
       prolonged_stay_L{h}      hospital stay longer than --prolonged-days, predicted at +h hours
       icu_admission_L0         ICU admission (or death, as in ETHOS) before discharge, at admission
       composite_L0             any of mortality, ICU admission, prolonged stay, at admission
   A landmark h > 0 keeps only admissions still in hospital at admission + h.

Usage (repo root):
  python scripts/baselines/prepare_medstab.py --out data/medstab \
      --variant b0=data/mimic-2.2-meds-ed --variant cs=data/mimic-2.2-meds-ed-concepts-s \
      --variant cc=data/mimic-2.2-meds-ed-concepts-c
The first --variant defines the labels; all variants must contain the same subjects and shards.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import timedelta
from pathlib import Path

import polars as pl

ADM, DC, DEATH, ICU = "HOSPITAL_ADMISSION", "HOSPITAL_DISCHARGE", "MEDS_DEATH", "ICU_ADMISSION"


def layout(meds_dir: Path, tuning_shards: set[str]) -> list[tuple[Path, str, str]]:
    """(source shard, view split, view shard name) for every MEDS data shard."""
    out = []
    for fp in sorted((meds_dir / "data").glob("*/*.parquet")):
        split, shard = fp.parent.name, fp.stem
        if split == "train":
            out.append((fp, "tuning" if shard in tuning_shards else "train", shard))
        elif split in ("test", "held_out"):
            out.append((fp, "held_out", shard))
        elif split == "tuning":
            out.append((fp, "tuning", shard))
        else:
            raise SystemExit(f"Unexpected split folder {split!r} in {meds_dir}/data")
    if not any(s == "tuning" for _, s, _ in out):
        raise SystemExit("No tuning shard: pass --tuning-shards with one of the train shard names")
    return out


def build_view(name: str, meds_dir: Path, view_dir: Path, tuning_shards: set[str]) -> list[tuple[str, str, Path]]:
    if view_dir.exists():
        shutil.rmtree(view_dir)
    (view_dir / "metadata").mkdir(parents=True)
    splits, shards = [], []
    for src, split, shard in layout(meds_dir, tuning_shards):
        dst = view_dir / "data" / split / f"{shard}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(src.resolve(), dst.parent), dst)
        subj = pl.scan_parquet(src).select(pl.col("subject_id").unique()).collect()
        splits.append(subj.with_columns(pl.lit(split).alias("split")))
        shards.append((split, shard, src))
    pl.concat(splits).write_parquet(view_dir / "metadata" / "subject_splits.parquet")
    md = meds_dir / "metadata"
    if (md / "codes.parquet").exists():
        shutil.copy(md / "codes.parquet", view_dir / "metadata" / "codes.parquet")
    ds = json.loads((md / "dataset.json").read_text()) if (md / "dataset.json").exists() else {}
    ds.setdefault("dataset_name", f"mimic-iv-ed-{name}")
    ds.setdefault("dataset_version", "2.2")
    ds.setdefault("etl_name", "ethos-ares MEDS extraction")
    ds.setdefault("etl_version", "0.1.1")
    ds.setdefault("meds_version", "0.3.3")
    (view_dir / "metadata" / "dataset.json").write_text(json.dumps(ds, indent=2))
    return shards


def admissions(meds_dir: Path, prolonged_days: float) -> pl.DataFrame:
    """One row per hospital admission with its outcome, as ETHOS matches admission -> next discharge/death."""
    lf = pl.scan_parquet(sorted((meds_dir / "data").glob("*/*.parquet")))
    ev = (lf.select("subject_id", "time", "code")
          .filter(pl.col("code").str.starts_with(ADM) | pl.col("code").str.starts_with(DC)
                  | (pl.col("code") == DEATH) | pl.col("code").str.starts_with(ICU))
          .with_columns(pl.when(pl.col("code").str.starts_with(ADM)).then(pl.lit("adm"))
                        .when(pl.col("code") == DEATH).then(pl.lit("death"))
                        .when(pl.col("code").str.starts_with(DC + "//DIED")).then(pl.lit("death"))
                        .when(pl.col("code").str.starts_with(DC)).then(pl.lit("dc"))
                        .otherwise(pl.lit("icu")).alias("kind"))
          .select("subject_id", "time", "kind").unique().collect())
    adm = ev.filter(pl.col("kind") == "adm").select("subject_id", pl.col("time").alias("adm_time")).sort("subject_id", "adm_time")
    # end of stay = first discharge or death at/after admission (death wins a tie, as death ends the stay)
    end = (ev.filter(pl.col("kind").is_in(["dc", "death"]))
           .group_by("subject_id", "time").agg((pl.col("kind") == "death").any().alias("died"))
           .rename({"time": "end_time"}).sort("subject_id", "end_time"))
    a = adm.join_asof(end, left_on="adm_time", right_on="end_time", by="subject_id", strategy="forward", check_sortedness=False)
    # a later admission before this "end" means the matched end belongs to another stay: drop (censored/overlap)
    nxt = adm.with_columns(pl.col("adm_time").shift(-1).over("subject_id").alias("next_adm"))
    a = a.join(nxt, on=["subject_id", "adm_time"]).filter(
        pl.col("end_time").is_not_null() & (pl.col("next_adm").is_null() | (pl.col("end_time") <= pl.col("next_adm"))))
    icu = ev.filter(pl.col("kind") == "icu").select("subject_id", pl.col("time").alias("icu_time")).sort("subject_id", "icu_time")
    a = a.sort("subject_id", "adm_time").join_asof(icu, left_on="adm_time", right_on="icu_time", by="subject_id", strategy="forward", check_sortedness=False)
    return a.with_columns(
        (pl.col("icu_time").is_not_null() & (pl.col("icu_time") <= pl.col("end_time"))).alias("icu"),
        ((pl.col("end_time") - pl.col("adm_time")) > timedelta(days=prolonged_days)).alias("prolonged"),
    ).select("subject_id", "adm_time", "end_time", "died", "icu", "prolonged").unique(["subject_id", "adm_time"]).sort("subject_id", "adm_time")


def task_frames(a: pl.DataFrame, landmarks: list[int]) -> dict[str, pl.DataFrame]:
    out = {}
    for h in landmarks:
        live = a.filter(pl.col("end_time") > pl.col("adm_time") + timedelta(hours=h)) if h else a
        pt = (pl.col("adm_time") + timedelta(hours=h)).alias("prediction_time")
        out[f"hospital_mortality_L{h}"] = live.select("subject_id", pt, pl.col("died").alias("boolean_value"))
        out[f"prolonged_stay_L{h}"] = live.select("subject_id", pt, pl.col("prolonged").alias("boolean_value"))
    out["icu_admission_L0"] = a.select("subject_id", pl.col("adm_time").alias("prediction_time"),
                                       (pl.col("icu") | pl.col("died")).alias("boolean_value"))
    out["composite_L0"] = a.select("subject_id", pl.col("adm_time").alias("prediction_time"),
                                   (pl.col("died") | pl.col("icu") | pl.col("prolonged")).alias("boolean_value"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/medstab"))
    ap.add_argument("--variant", action="append", required=True, help="name=MEDS_dir (first one defines labels)")
    ap.add_argument("--tuning-shards", default="13", help="comma-separated train shard names used for tuning")
    ap.add_argument("--landmarks", default="0,24,48", help="hours after admission for mortality/prolonged stay")
    ap.add_argument("--prolonged-days", type=float, default=10.0)
    a = ap.parse_args()
    tuning = set(a.tuning_shards.split(","))
    variants = [v.split("=", 1) for v in a.variant]

    ref_shards = None
    for name, d in variants:
        shards = build_view(name, Path(d), a.out / "views" / name, tuning)
        sig = [(s, k) for s, k, _ in shards]
        ref_shards = ref_shards or (sig, shards)
        if sig != ref_shards[0]:
            raise SystemExit(f"{name}: shard layout differs from {variants[0][0]}")
        print(f"view {name}: {len(shards)} shards -> {a.out / 'views' / name}")

    adm = admissions(Path(variants[0][1]), a.prolonged_days)
    report = {"admissions": adm.height, "prolonged_days": a.prolonged_days, "tasks": {}}
    for task, df in task_frames(adm, [int(x) for x in a.landmarks.split(",")]).items():
        tdir = a.out / "tasks" / task
        if tdir.exists():
            shutil.rmtree(tdir)
        df = df.with_columns(pl.col("prediction_time").cast(pl.Datetime("us")), pl.col("boolean_value").cast(pl.Boolean))
        rep = {}
        for split, shard, src in ref_shards[1]:
            subj = pl.scan_parquet(src).select(pl.col("subject_id").unique()).collect()
            part = df.join(subj, on="subject_id", how="semi").sort("subject_id", "prediction_time")
            (tdir / split).mkdir(parents=True, exist_ok=True)
            part.write_parquet(tdir / split / f"{shard}.parquet")
            r = rep.setdefault(split, [0, 0])
            r[0] += part.height
            r[1] += int(part["boolean_value"].sum())
        report["tasks"][task] = {s: {"n": n, "positives": p, "prevalence": round(p / max(n, 1), 4)} for s, (n, p) in rep.items()}
        print(f"{task:24s} " + "  ".join(f"{s}: {n:,} ({p / max(n, 1):.1%})" for s, (n, p) in rep.items()))
    # tasks with the same landmark must have the same rows in the same order: run_medstab.sh tabularizes once
    # per variant and landmark and reuses those features for every task of the landmark
    for split, shard, _ in ref_shards[1]:
        keys = {}
        for tdir in sorted((a.out / "tasks").glob("*_L*")):
            k = pl.read_parquet(tdir / split / f"{shard}.parquet").select("subject_id", "prediction_time")
            lm = tdir.name.rsplit("_", 1)[1]
            if lm in keys and not keys[lm].equals(k):
                raise SystemExit(f"{tdir.name}: rows differ from other {lm} tasks in {split}/{shard}")
            keys.setdefault(lm, k)
    (a.out / "tasks" / "labels_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
