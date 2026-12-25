#!/usr/bin/env python
"""Mechanism check for the chart-time inflation: is the admission's OWN discharge summary already on the
timeline at the prediction time, and for which admissions?

For every admission of a landmark task (labels from prepare_medstab.py), it finds the admission (time + hadm_id)
in the MEDS cohort and checks whether a NOTE//DISCHARGE marker with the same hadm_id lies at or before the
prediction time, under chart-time placement (C-c) and store-time placement (C-s). Reported separately for
positive (prolonged stay) and negative (shorter stay) admissions, plus how well the bare marker alone
separates them (AUROC of "own summary visible" as a score for the NEGATIVE class).

Usage (repo root, medstab env):
  python scripts/baselines/ds_leak_check.py --tasks prolonged_stay_L24 prolonged_stay_L48 --split held_out
Output: counts only (safe to share), also written to results/ds_leak_check.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

MEDS = {"c": Path("data/mimic-2.2-meds-ed-concepts-c"), "s": Path("data/mimic-2.2-meds-ed-concepts-s")}
ADM, DS = "HOSPITAL_ADMISSION", "NOTE//DISCHARGE"


def events(meds_dir: Path, splits: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    files = [f for s in splits for f in sorted((meds_dir / "data" / s).glob("*.parquet"))]
    lf = pl.scan_parquet(files).select("subject_id", "time", "code", pl.col("hadm_id").cast(pl.Int64))
    adm = (lf.filter(pl.col("code").str.starts_with(ADM)).select("subject_id", pl.col("time").alias("adm_time"), "hadm_id")
           .unique(["subject_id", "adm_time"]).collect())
    ds = lf.filter(pl.col("code") == DS).select("hadm_id", pl.col("time").alias("ds_time")).collect()
    return adm, ds


def auroc(score: pl.Series, y: pl.Series) -> float:
    # binary score: AUROC = P(score_pos > score_neg) + 0.5 P(tie)
    pos, neg = score.filter(y == 1), score.filter(y == 0)
    p1, n1 = pos.mean(), neg.mean()
    return float(p1 * (1 - n1) + 0.5 * (p1 * n1 + (1 - p1) * (1 - n1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/medstab"))
    ap.add_argument("--tasks", nargs="+", default=["prolonged_stay_L24", "prolonged_stay_L48"])
    ap.add_argument("--split", default="held_out", help="view split of the labels: train, tuning or held_out")
    ap.add_argument("--out", type=Path, default=Path("results/ds_leak_check.md"))
    a = ap.parse_args()
    meds_splits = ["test"] if a.split == "held_out" else ["train"]
    ev = {v: events(d, meds_splits) for v, d in MEDS.items()}

    lines = [f"Own discharge summary on the timeline at the prediction time ({a.split} admissions)", "",
             "| Task | Placement | Label | Admissions | Own summary visible | Share |",
             "|---|---|---|---|---|---|"]
    sep_lines = ["", "| Task | Placement | AUROC of the bare marker for a SHORT stay | Short stays among admissions with it visible |",
                 "|---|---|---|---|"]
    for task in a.tasks:
        h = int(task.rsplit("_L", 1)[1])
        lab = (pl.read_parquet(sorted((a.root / "tasks" / task / a.split).glob("*.parquet")))
               .with_columns(pl.col("boolean_value").cast(pl.Int8).alias("y"),
                             (pl.col("prediction_time") - pl.duration(hours=h)).alias("adm_time")))
        for v in ("c", "s"):
            adm, ds = ev[v]
            df = lab.join(adm.with_columns(pl.col("adm_time").cast(lab.schema["adm_time"])),
                          on=["subject_id", "adm_time"], how="left")
            unmatched = df["hadm_id"].null_count()
            df = df.filter(pl.col("hadm_id").is_not_null())
            vis = (df.join(ds, on="hadm_id", how="left")
                   .with_columns((pl.col("ds_time").cast(lab.schema["prediction_time"]) <= pl.col("prediction_time"))
                                 .fill_null(False).alias("vis"))
                   .group_by("subject_id", "prediction_time").agg(pl.col("y").first(), pl.col("vis").any()))
            for y, name in ((0, "short stay (negative)"), (1, "prolonged stay (positive)")):
                g = vis.filter(pl.col("y") == y)
                k = int(g["vis"].sum())
                lines.append(f"| {task} | C-{v} | {name} | {g.height:,} | {k:,} | {k / max(g.height, 1):.1%} |")
            shown = vis.filter(pl.col("vis"))
            short_share = (1 - shown["y"].mean()) if shown.height else float("nan")
            sep_lines.append(f"| {task} | C-{v} | {auroc(vis['vis'].cast(pl.Int8), 1 - vis['y']):.3f} | "
                             f"{short_share:.1%} of {shown.height:,} |")
            if unmatched:
                print(f"note: {task} C-{v}: {unmatched:,} label rows not matched to an admission (excluded)")
    text = "\n".join(lines + sep_lines) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
