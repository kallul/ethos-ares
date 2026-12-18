#!/usr/bin/env python
"""Robustness check for the MEDS-Tab baseline: same hyperparameters for every variant, several seeds.

The sweeps tune each variant separately, so a variant can win or lose ~0.005-0.01 AUROC by tuning luck alone.
Here every variant of a task is refitted with the hyperparameters of the reference variant's (B0) best trial
(model parameters, boosting rounds, early stopping, min_code_inclusion_count), once per seed. Only the input
features differ between variants, and the seeds measure the training noise.

  fit:       python scripts/baselines/refit_fixed.py fit --tasks prolonged_stay_L48 ... --variants b0 cs cc
  evaluate:  python scripts/baselines/refit_fixed.py evaluate --tasks ... --variants b0 cs cc

Fits go to $ROOT/fixed/<variant>/<task>/seed<k>/. Per (variant, task) the first seed runs alone (it builds the
matrix cache), the other seeds then run --n-jobs at a time; the cache is deleted afterwards.
evaluate writes results/medstab_fixed.{csv,md}: per variant the AUROC of each seed, and the AUROC of the
seed-averaged prediction with paired patient-level bootstrap CIs for every pair of variants.
"""
from __future__ import annotations

import argparse
import itertools
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_medstab import METRICS, boot_indices, ci  # noqa: E402

CONF = Path(__file__).resolve().parent / "medstab_conf"


def best_params(root: Path, ref: str, task: str) -> list[str]:
    cfgs = sorted((root / "models" / ref / task).glob("*/best_trial/config.log"))
    if not cfgs:
        raise SystemExit(f"No best trial for {ref}/{task} under {root}/models")
    c = OmegaConf.load(cfgs[-1])
    m, t = c.model_launcher.model, c.model_launcher.training_params
    ov = [f"+model_launcher.model.{k}={m[k]}" for k in ("eta", "lambda", "alpha", "subsample", "min_child_weight", "max_depth")]
    ov += [f"model_launcher.training_params.num_boost_round={t.num_boost_round}",
           f"model_launcher.training_params.early_stopping_rounds={t.early_stopping_rounds}",
           f"tabularization.min_code_inclusion_count={c.tabularization.min_code_inclusion_count}"]
    return ov


def preds_path(root: Path, v: str, task: str, seed: int) -> Path | None:
    hits = sorted((root / "fixed" / v / task / f"seed{seed}").glob("*/sweep_results/*/held_out_predictions.parquet"))
    return hits[-1] if hits else None


def fit(a) -> None:
    for task in a.tasks:
        params = best_params(a.root, a.ref, task)
        print(f"{task}: {a.ref} best -> {' '.join(p.split('model.')[-1].split('params.')[-1].split('tabularization.')[-1] for p in params)}", flush=True)
        for v in a.variants:
            run_dir = a.root / "runs" / v / task.rsplit("_", 1)[1]
            common = [f"input_dir={a.root}/views/{v}/data", f"output_dir={run_dir}",
                      f"input_label_dir={a.root}/tasks/{task}/", f"task_name={task}", "model_launcher=xgboost_ethos"]

            def one(seed: int) -> None:
                if preds_path(a.root, v, task, seed):
                    return
                out = a.root / "fixed" / v / task / f"seed{seed}"
                out.mkdir(parents=True, exist_ok=True)
                cmd = ["meds-tab-model", "--config-dir", str(CONF), *common, *params,
                       f"+model_launcher.model.seed={seed}", f"seed={seed}", f"output_model_dir={out}/"]
                with open(out / "fit.log", "w") as log:
                    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                if r.returncode or not preds_path(a.root, v, task, seed):
                    raise SystemExit(f"{v}/{task}/seed{seed} failed: see {out / 'fit.log'}")
                print(f"  {v}/{task}/seed{seed} done", flush=True)

            one(a.seeds[0])  # alone: builds the matrix cache
            with ThreadPoolExecutor(a.n_jobs) as ex:
                list(ex.map(one, a.seeds[1:]))
            shutil.rmtree(run_dir / ".cache" / "matrices", ignore_errors=True)


def evaluate(a) -> None:
    rows, lines = [], []
    hdr = "| Task | Variant | AUROC per seed | AUROC seed-avg [95% CI] | AUPRC seed-avg | " + \
          " | ".join(f"Δ vs {r}" for r in a.variants[:-1]) + " |"
    lines += [hdr, "|" + "---|" * (5 + len(a.variants) - 1)]
    for task in a.tasks:
        preds = {}
        for v in a.variants:
            fs = [preds_path(a.root, v, task, s) for s in a.seeds]
            if not all(fs):
                print(f"skip {task}: {v} missing seeds", file=sys.stderr)
                break
            dfs = [pl.read_parquet(f).select("subject_id", "prediction_time",
                                             pl.col("boolean_value").cast(pl.Int8).alias("y"),
                                             pl.col("predicted_boolean_probability").alias(f"p{i}"))
                   for i, f in enumerate(fs)]
            df = dfs[0]
            for d in dfs[1:]:
                df = df.join(d.drop("y"), on=["subject_id", "prediction_time"])
            preds[v] = df.sort("subject_id", "prediction_time")
        if len(preds) < len(a.variants):
            continue
        keys = preds[a.variants[0]].select("subject_id", "prediction_time")
        for v in a.variants:
            if not preds[v].select("subject_id", "prediction_time").equals(keys):
                raise SystemExit(f"{task}: {v} scored different admissions than {a.variants[0]}")
        y = preds[a.variants[0]]["y"].to_numpy()
        P = {v: np.column_stack([preds[v][f"p{i}"].to_numpy() for i in range(len(a.seeds))]) for v in a.variants}
        avg = {v: P[v].mean(1) for v in a.variants}
        draws = boot_indices(keys["subject_id"].to_numpy(), a.n_boot, np.random.default_rng(0))
        boot = {v: np.array([METRICS["auroc"](y[i], avg[v][i]) for i in draws]) for v in a.variants}
        for j, v in enumerate(a.variants):
            per_seed = [METRICS["auroc"](y, P[v][:, s]) for s in range(len(a.seeds))]
            auc, auprc = METRICS["auroc"](y, avg[v]), METRICS["auprc"](y, avg[v])
            lo, hi = ci(list(boot[v]))
            row = {"task": task, "variant": v, "auroc_seed_avg": auc, "auroc_lo": lo, "auroc_hi": hi,
                   "auprc_seed_avg": auprc, **{f"auroc_seed{a.seeds[s]}": x for s, x in enumerate(per_seed)}}
            cells = []
            for r in a.variants[:-1]:
                if a.variants.index(r) >= j:
                    cells.append("")
                    continue
                d = boot[v] - boot[r]
                dlo, dhi = ci(list(d))
                seed_d = [METRICS["auroc"](y, P[v][:, s]) - METRICS["auroc"](y, P[r][:, s]) for s in range(len(a.seeds))]
                row |= {f"d_vs_{r}": auc - METRICS["auroc"](y, avg[r]), f"d_vs_{r}_lo": dlo, f"d_vs_{r}_hi": dhi,
                        f"d_vs_{r}_seed_min": min(seed_d), f"d_vs_{r}_seed_max": max(seed_d)}
                cells.append(f"{row[f'd_vs_{r}']:+.3f} [{dlo:+.3f}, {dhi:+.3f}] (seeds {min(seed_d):+.3f}..{max(seed_d):+.3f})")
            rows.append(row)
            lines.append(f"| {task} | {v} | {' '.join(f'{x:.3f}' for x in per_seed)} | {auc:.3f} [{lo:.3f}, {hi:.3f}] "
                         f"| {auprc:.3f} | " + " | ".join(cells) + " |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(a.out.with_suffix(".csv"))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fit", "evaluate"])
    ap.add_argument("--root", type=Path, default=Path("data/medstab"))
    ap.add_argument("--ref", default="b0", help="variant whose best hyperparameters every variant uses")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["b0", "cs", "cc"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/medstab_fixed"))
    a = ap.parse_args()
    fit(a) if a.action == "fit" else evaluate(a)


if __name__ == "__main__":
    main()
