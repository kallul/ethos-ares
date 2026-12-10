#!/usr/bin/env python
"""Summarise MEDS-Tab XGBoost results on the held-out (ETHOS test) patients.

For every <models_dir>/<variant>/<task>/<timestamp>/best_trial/held_out_predictions.parquet (latest timestamp):
  AUROC, AUPRC, Brier score with 95% CIs from a patient-level bootstrap (patients resampled, since one
  patient can have several admissions), and, for each variant other than the reference, the paired
  difference in AUROC/AUPRC against the reference on the same admissions (same bootstrap draws).

Output: <out>.csv and <out>.md (aggregate numbers only: safe to share).
Usage:  python scripts/baselines/evaluate_medstab.py --models data/medstab/models --ref b0 --out results/medstab_xgb
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve), ties handled as one threshold."""
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="mergesort")
    y, p = y[o], p[o]
    tp = np.cumsum(y)
    last = np.r_[p[1:] != p[:-1], True]  # last index of each tied score
    tp, k = tp[last], np.arange(1, len(y) + 1)[last]
    prec, rec = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


METRICS = {"auroc": auroc, "auprc": auprc, "brier": brier}


def latest_predictions(models: Path) -> dict[tuple[str, str], pl.DataFrame]:
    out = {}
    for variant_dir in sorted(p for p in models.iterdir() if p.is_dir()):
        for task_dir in sorted(p for p in variant_dir.iterdir() if p.is_dir()):
            runs = sorted(task_dir.glob("*/best_trial/held_out_predictions.parquet"))
            if runs:
                df = pl.read_parquet(runs[-1]).select(
                    "subject_id", "prediction_time", pl.col("boolean_value").cast(pl.Int8).alias("y"),
                    pl.col("predicted_boolean_probability").alias("p"))
                out[(variant_dir.name, task_dir.name)] = df
    return out


def boot_indices(subjects: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[np.ndarray]:
    uniq, inv = np.unique(subjects, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        draws.append(np.concatenate([rows[i] for i in pick]))
    return draws


def ci(x: list[float]) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    return (np.nan, np.nan) if a.size == 0 else (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=Path("data/medstab/models"))
    ap.add_argument("--ref", default="b0")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/medstab_xgb"))
    a = ap.parse_args()
    preds = latest_predictions(a.models)
    if not preds:
        raise SystemExit(f"No best_trial/held_out_predictions.parquet under {a.models}")
    rows = []
    for task in sorted({t for _, t in preds}):
        variants = sorted(v for v, t in preds if t == task)
        ref = preds.get((a.ref, task))
        # one bootstrap over the admissions every variant of this task scored, so differences are paired
        keys = None
        for v in variants:
            k = preds[(v, task)].select("subject_id", "prediction_time")
            keys = k if keys is None else keys.join(k, on=["subject_id", "prediction_time"], how="semi")
        keys = keys.unique().sort("subject_id", "prediction_time")
        aligned = {v: keys.join(preds[(v, task)], on=["subject_id", "prediction_time"], how="left") for v in variants}
        rng = np.random.default_rng(a.seed)
        draws = boot_indices(keys["subject_id"].to_numpy(), a.n_boot, rng)
        boot = {v: {m: [] for m in METRICS} for v in variants}
        for idx in draws:
            for v in variants:
                y, p = aligned[v]["y"].to_numpy()[idx], aligned[v]["p"].to_numpy()[idx]
                for m, f in METRICS.items():
                    boot[v][m].append(f(y, p))
        for v in variants:
            y, p = aligned[v]["y"].to_numpy(), aligned[v]["p"].to_numpy()
            row = {"task": task, "variant": v, "n": len(y), "positives": int(y.sum()),
                   "n_scored_all_variants": keys.height}
            for m, f in METRICS.items():
                row[m] = f(y, p)
                row[f"{m}_lo"], row[f"{m}_hi"] = ci(boot[v][m])
            if ref is not None and v != a.ref:
                for m in ("auroc", "auprc"):
                    d = np.asarray(boot[v][m]) - np.asarray(boot[a.ref][m])
                    row[f"d_{m}_vs_{a.ref}"] = row[m] - auroc_or(aligned[a.ref], m)
                    row[f"d_{m}_lo"], row[f"d_{m}_hi"] = ci(list(d))
                    row[f"d_{m}_p_le0"] = float(np.nanmean(d <= 0))
            rows.append(row)
    df = pl.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(a.out.with_suffix(".csv"))
    lines = ["| Task | Variant | n (pos) | AUROC [95% CI] | AUPRC [95% CI] | Brier | ΔAUROC vs " + a.ref + " [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        d = (f"{r[f'd_auroc_vs_{a.ref}']:+.3f} [{r['d_auroc_lo']:+.3f}, {r['d_auroc_hi']:+.3f}]"
             if f"d_auroc_vs_{a.ref}" in r else "ref" if r["variant"] == a.ref else "")
        lines.append(f"| {r['task']} | {r['variant']} | {r['n']:,} ({r['positives']:,}) | "
                     f"{r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}] | "
                     f"{r['auprc']:.3f} [{r['auprc_lo']:.3f}, {r['auprc_hi']:.3f}] | {r['brier']:.4f} | {d} |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def auroc_or(df: pl.DataFrame, m: str) -> float:
    return METRICS[m](df["y"].to_numpy(), df["p"].to_numpy())


if __name__ == "__main__":
    main()
