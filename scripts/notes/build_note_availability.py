#!/usr/bin/env python
"""Step 2 - Note availability table for "When Notes Arrive".

Builds one row per MIMIC-IV-Note note with the time it became *readable*
(avail_time = max(charttime, storetime)), then measures how much a
charttime-keyed pipeline would leak at ARES-style landmarks.

Outputs (default: data/notes/ and results/notes/, both git-ignored):
  data/notes/note_availability.parquet   one row per note, no text
  results/notes/lag_by_type.csv          lag distribution per note type
  results/notes/landmark_pending.csv     charted-but-not-yet-readable notes per landmark
  results/notes/discharge_summary_timing.csv
  results/notes/summary.md               all headline numbers in one place
  results/notes/fig_lag_distribution.png
  results/notes/fig_landmark_pending.png

The note text is never loaded into memory: files are streamed row by row and
only metadata columns are kept, so this runs on a laptop.

Usage (from the repo root, ethos env active):
  python scripts/notes/build_note_availability.py \
      --note-dir ~/PhD_ULisboa/"Clinical Datasets"/MIMIC/mimic-iv-note-2.2/note \
      --hosp-dir ~/PhD_ULisboa/"Clinical Datasets"/MIMIC/mimic-iv-2.2/hosp

Add --max-rows 200000 for a quick trial run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
import time
from pathlib import Path

import polars as pl

csv.field_size_limit(sys.maxsize)

META_COLS = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime"]
NOTE_FILES = {"radiology": "radiology.csv.gz", "discharge": "discharge.csv.gz"}
TYPE_LABELS = {"RR": "Radiology report", "AR": "Radiology addendum", "DS": "Discharge summary"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def stream_note_meta(path: Path, max_rows: int | None) -> pl.DataFrame:
    """Read only metadata columns from a large gzipped note CSV, skipping the text."""
    cols = {c: [] for c in META_COLS}
    t0 = time.time()
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {c: header.index(c) for c in META_COLS}
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            for c, j in idx.items():
                cols[c].append(row[j])
            if (i + 1) % 500_000 == 0:
                print(f"    {path.name}: {i + 1:,} rows ({time.time() - t0:.0f}s)", flush=True)
    n = len(cols["note_id"])
    print(f"    {path.name}: {n:,} rows read in {time.time() - t0:.0f}s", flush=True)

    df = pl.DataFrame(cols)
    return df.with_columns(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("hadm_id").replace("", None).cast(pl.Float64).cast(pl.Int64),
        pl.col("note_seq").replace("", None).cast(pl.Int64),
        pl.col("charttime").replace("", None).str.to_datetime(strict=False),
        pl.col("storetime").replace("", None).str.to_datetime(strict=False),
    )


def load_admissions(hosp_dir: Path) -> pl.DataFrame:
    adm = pl.read_csv(
        hosp_dir / "admissions.csv.gz",
        columns=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime"],
        schema_overrides={"admittime": pl.Utf8, "dischtime": pl.Utf8, "edregtime": pl.Utf8},
    ).with_columns(
        pl.col(c).replace("", None).str.to_datetime(strict=False)
        for c in ["admittime", "dischtime", "edregtime"]
    )
    # The encounter starts at ED registration when there was one.
    return adm.with_columns(
        pl.min_horizontal("edregtime", "admittime").alias("encounter_start")
    ).filter(pl.col("admittime").is_not_null() & pl.col("dischtime").is_not_null())


# --------------------------------------------------------------------------- #
# Core table
# --------------------------------------------------------------------------- #
def build_availability(notes: pl.DataFrame) -> pl.DataFrame:
    """avail_time = max(charttime, storetime); null when storetime is missing."""
    return notes.with_columns(
        pl.when(pl.col("storetime").is_null())
        .then(None)
        .otherwise(pl.max_horizontal("charttime", "storetime"))
        .alias("avail_time"),
        ((pl.col("storetime") - pl.col("charttime")).dt.total_seconds() / 3600).alias("lag_h"),
        pl.col("storetime").is_null().alias("missing_storetime"),
        (pl.col("storetime") < pl.col("charttime")).fill_null(False).alias("negative_lag"),
    )


def lag_summary(av: pl.DataFrame) -> pl.DataFrame:
    q = lambda p: pl.col("lag_h").quantile(p).round(2)
    return (
        av.group_by("note_type")
        .agg(
            pl.len().alias("n_notes"),
            pl.col("missing_storetime").sum().alias("n_missing_storetime"),
            pl.col("negative_lag").sum().alias("n_negative_lag"),
            q(0.10).alias("p10_h"),
            q(0.25).alias("p25_h"),
            q(0.50).alias("median_h"),
            q(0.75).alias("p75_h"),
            q(0.90).alias("p90_h"),
            q(0.99).alias("p99_h"),
            (pl.col("lag_h") > 1).mean().round(4).alias("share_over_1h"),
            (pl.col("lag_h") > 6).mean().round(4).alias("share_over_6h"),
            (pl.col("lag_h") > 24).mean().round(4).alias("share_over_24h"),
        )
        .sort("note_type")
    )


# --------------------------------------------------------------------------- #
# Leakage at landmarks (radiology, current encounter)
# --------------------------------------------------------------------------- #
def landmark_pending(av: pl.DataFrame, adm: pl.DataFrame, landmarks: list[int]) -> pl.DataFrame:
    """For each landmark (hours after admittime): how many notes from the current
    encounter are already charted but not yet readable?"""
    rad = av.filter(pl.col("note_type").is_in(["RR", "AR"])).select(
        "subject_id", "charttime", "avail_time"
    )
    # Attach notes to the encounter whose window contains their charttime
    # (radiology hadm_id is often empty, e.g. ED imaging before admission).
    enc_notes = (
        adm.select("subject_id", "hadm_id", "encounter_start", "dischtime")
        .join(rad, on="subject_id", how="inner")
        .filter(
            (pl.col("charttime") >= pl.col("encounter_start"))
            & (pl.col("charttime") < pl.col("dischtime"))
        )
        .select("hadm_id", "charttime", "avail_time")
    )

    lm = pl.DataFrame({"landmark_h": landmarks})
    at_risk = (
        adm.select("hadm_id", "admittime", "dischtime")
        .join(lm, how="cross")
        .with_columns((pl.col("admittime") + pl.duration(hours=pl.col("landmark_h"))).alias("t"))
        .filter(pl.col("dischtime") > pl.col("t"))  # still in hospital at the landmark
        .select("hadm_id", "landmark_h", "t")
    )

    per_adm = (
        at_risk.join(enc_notes, on="hadm_id", how="left")
        .with_columns(
            (pl.col("charttime") < pl.col("t")).fill_null(False).alias("charted"),
            (pl.col("avail_time") < pl.col("t")).fill_null(False).alias("readable"),
        )
        .with_columns((pl.col("charted") & ~pl.col("readable")).alias("pending"))
        .group_by("hadm_id", "landmark_h")
        .agg(
            pl.col("charted").sum().alias("n_charted"),
            pl.col("readable").sum().alias("n_readable"),
            pl.col("pending").sum().alias("n_pending"),
        )
    )

    # The admission's OWN discharge summary: visible to a charttime-keyed model
    # while the patient is still in hospital, versus actually readable (storetime).
    own_ds = (
        av.filter(pl.col("note_type") == "DS")
        .select("hadm_id", pl.col("charttime").alias("ds_chart"), pl.col("avail_time").alias("ds_avail"))
        .group_by("hadm_id")
        .agg(pl.col("ds_chart").min(), pl.col("ds_avail").min())
    )
    per_adm = (
        per_adm.join(at_risk.select("hadm_id", "landmark_h", "t"), on=["hadm_id", "landmark_h"])
        .join(own_ds, on="hadm_id", how="left")
        .with_columns(
            (pl.col("ds_chart") < pl.col("t")).fill_null(False).alias("own_ds_visible_by_charttime"),
            (pl.col("ds_avail") < pl.col("t")).fill_null(False).alias("own_ds_readable_by_storetime"),
        )
    )

    return (
        per_adm.group_by("landmark_h")
        .agg(
            pl.len().alias("admissions_in_hospital"),
            (pl.col("n_charted") > 0).mean().round(4).alias("share_with_charted_note"),
            (pl.col("n_pending") > 0).mean().round(4).alias("share_with_pending_note"),
            pl.col("n_charted").sum().alias("notes_charted"),
            pl.col("n_pending").sum().alias("notes_pending"),
            pl.col("own_ds_visible_by_charttime").mean().round(4).alias("share_own_ds_visible_charttime"),
            pl.col("own_ds_readable_by_storetime").mean().round(4).alias("share_own_ds_readable_storetime"),
        )
        .with_columns(
            (pl.col("notes_pending") / pl.col("notes_charted")).round(4).alias("share_of_charted_pending")
        )
        .sort("landmark_h")
    )


# --------------------------------------------------------------------------- #
# Discharge summaries: current admission and prior admissions
# --------------------------------------------------------------------------- #
def discharge_timing(av: pl.DataFrame, adm: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    ds = av.filter(pl.col("note_type") == "DS").select(
        "subject_id", pl.col("hadm_id").alias("ds_hadm_id"), "charttime", "avail_time"
    )

    # (a) Summary of the admission itself, relative to discharge time.
    cur = (
        ds.join(adm.select("hadm_id", "dischtime"), left_on="ds_hadm_id", right_on="hadm_id")
        .with_columns(
            ((pl.col("avail_time") - pl.col("dischtime")).dt.total_seconds() / 3600).alias(
                "hours_after_discharge"
            )
        )
    )
    q = lambda p: pl.col("hours_after_discharge").quantile(p).round(2)
    cur_stats = cur.select(
        pl.len().alias("n_summaries_linked"),
        (pl.col("avail_time") <= pl.col("dischtime")).mean().round(4).alias("share_readable_by_discharge"),
        (pl.col("hours_after_discharge") <= 24).mean().round(4).alias("share_readable_within_24h"),
        q(0.10).alias("p10_h_after_dc"),
        q(0.50).alias("median_h_after_dc"),
        q(0.90).alias("p90_h_after_dc"),
    )

    # (b) Prior summaries available when a new admission starts.
    prior = (
        adm.select("subject_id", "hadm_id", "encounter_start")
        .join(ds, on="subject_id", how="inner")
        .filter(pl.col("ds_hadm_id") != pl.col("hadm_id"))
        .group_by("hadm_id")
        .agg(
            (pl.col("charttime") < pl.col("encounter_start")).any().alias("prior_by_charttime"),
            (pl.col("avail_time") < pl.col("encounter_start")).any().alias("prior_by_storetime"),
        )
    )
    n_adm = adm.height
    n_chart = prior["prior_by_charttime"].sum()
    n_store = prior["prior_by_storetime"].sum()
    prior_stats = {
        "admissions": n_adm,
        "with_prior_summary_by_charttime": int(n_chart),
        "with_prior_summary_by_storetime": int(n_store),
        "share_with_prior_summary_storetime": round(n_store / n_adm, 4),
        "leaky_prior_summaries": int(n_chart - n_store),
    }
    return cur_stats, prior_stats


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def make_figures(av: pl.DataFrame, lm: pl.DataFrame, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Fig 1a: cumulative share of notes readable within x hours of charttime (log x-axis).
    fig, ax = plt.subplots(figsize=(7, 4))
    lo, hi = 1 / 60, 24 * 60  # 1 minute .. 60 days
    for nt, color in [("RR", "#2f5d9b"), ("AR", "#7fa3d1"), ("DS", "#c0504d")]:
        lags = av.filter((pl.col("note_type") == nt) & pl.col("lag_h").is_not_null())["lag_h"].to_numpy()
        if lags.size:
            x = np.sort(np.clip(lags, lo, hi))
            y = np.arange(1, x.size + 1) / x.size * 100
            ax.step(x, y, where="post", color=color, linewidth=1.8,
                    label=f"{TYPE_LABELS[nt]} (median {np.median(lags):.1f} h, n={lags.size:,})")
    for h in (6, 24):
        ax.axvline(h, color="#bbbbbb", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 100)
    ticks = [1 / 60, 10 / 60, 1, 6, 24, 24 * 7, 24 * 30]
    ax.set_xticks(ticks, ["1 min", "10 min", "1 h", "6 h", "1 d", "1 wk", "1 mo"])
    ax.set_xlabel("Time since charttime")
    ax.set_ylabel("% of notes readable (storetime passed)")
    ax.set_title("Notes become readable hours to days after they are charted")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_lag_distribution.png", dpi=200)
    plt.close(fig)

    # Fig 1b: what a charttime-keyed model would see that nobody could read yet.
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = [f"+{h} h" if h else "admission" for h in lm["landmark_h"].to_list()]
    xi = np.arange(len(x))

    ax.bar(xi, lm["share_with_charted_note"] * 100, color="#c9d6e8", label="≥1 radiology note charted")
    ax.bar(xi, lm["share_with_pending_note"] * 100, color="#2f5d9b", label="≥1 charted but not yet readable")
    ax.set_title("Radiology reports from the current stay", fontsize=11)

    w = 0.38
    ax2.bar(xi - w / 2, lm["share_own_ds_visible_charttime"] * 100, w, color="#c0504d",
            label="visible if keyed on charttime")
    ax2.bar(xi + w / 2, lm["share_own_ds_readable_storetime"] * 100, w, color="#2f5d9b",
            label="actually readable (storetime)")
    ax2.set_title("The admission's own discharge summary", fontsize=11)

    for a in (ax, ax2):
        a.set_xticks(xi, x)
        a.set_ylabel("% of admissions still in hospital")
        a.legend(frameon=False, fontsize=8.5, loc="upper left")
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    fig.suptitle("A charttime-keyed model sees notes nobody could read yet", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_landmark_pending.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note-dir", type=Path, required=True, help="folder with radiology.csv.gz, discharge.csv.gz")
    ap.add_argument("--hosp-dir", type=Path, required=True, help="MIMIC-IV hosp folder (admissions.csv.gz)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/notes"))
    ap.add_argument("--fig-dir", type=Path, default=Path("results/notes"))
    ap.add_argument("--landmarks", default="0,6,12,24,48", help="hours after admittime")
    ap.add_argument("--max-rows", type=int, default=None, help="per note file, for quick trials")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    landmarks = [int(x) for x in args.landmarks.split(",")]

    print("1/5 Reading note metadata (text is skipped)...", flush=True)
    notes = pl.concat(
        [stream_note_meta(args.note_dir.expanduser() / fn, args.max_rows) for fn in NOTE_FILES.values()]
    )
    av = build_availability(notes)
    av.write_parquet(args.out_dir / "note_availability.parquet")
    print(f"    wrote {args.out_dir / 'note_availability.parquet'} ({av.height:,} notes)")

    print("2/5 Lag distribution by note type...", flush=True)
    lags = lag_summary(av)
    lags.write_csv(args.fig_dir / "lag_by_type.csv")

    print("3/5 Loading admissions...", flush=True)
    adm = load_admissions(args.hosp_dir.expanduser())

    print("4/5 Landmark analysis and discharge-summary timing...", flush=True)
    lm = landmark_pending(av, adm, landmarks)
    lm.write_csv(args.fig_dir / "landmark_pending.csv")
    cur_stats, prior_stats = discharge_timing(av, adm)
    cur_stats.write_csv(args.fig_dir / "discharge_summary_timing.csv")

    print("5/5 Figures and summary...", flush=True)
    make_figures(av, lm, args.fig_dir)

    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        summary = "\n".join(
            [
                "# Note availability summary",
                "",
                f"Notes: {av.height:,}  |  admissions: {adm.height:,}"
                + (f"  |  TRIAL RUN, max {args.max_rows:,} rows per file" if args.max_rows else ""),
                "",
                "## Lag from charttime to storetime (hours)",
                "```",
                str(lags),
                "```",
                "",
                "## Leakage at landmarks: radiology notes charted but not yet readable,",
                "## and the admission's own discharge summary (charttime vs storetime)",
                "```",
                str(lm),
                "```",
                "",
                "## Discharge summary of the same admission, relative to dischtime",
                "```",
                str(cur_stats),
                "```",
                "",
                "## Prior discharge summaries available at a new encounter",
                *[f"- {k}: {v:,}" if isinstance(v, int) else f"- {k}: {v}" for k, v in prior_stats.items()],
            ]
        )
    (args.fig_dir / "summary.md").write_text(summary + "\n")
    print("\n" + summary)
    print(f"\nDone. Outputs in {args.out_dir}/ and {args.fig_dir}/")


if __name__ == "__main__":
    main()
