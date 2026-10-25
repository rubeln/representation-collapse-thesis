"""
predict.py - metrics for the trained Local Residual Cascade models
==================================================================
Loads the checkpoints written by ``train.py`` (no retraining) and evaluates
them with the same protocol as
``f_once_progressive_residual_regression/predict.py`` and
``regression_datasets/predict.py``: for each run the dataset is re-split
80/20 with seed ``SEED + run``, features/targets are standardised on that
split's training portion, and MAE/RMSE are computed on the held-out part
after de-normalising back to the original target scale.

Output: ``results_comparison/<Dataset>_<Target>_metrics_forward_once.csv``
with one row per run plus a ``mean`` row - the same layout the comparison
scripts in this repository expect.

Usage:
    python3 predict.py
    python3 predict.py --runs 5 --datasets Diabetes,Airfoil
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from datasets import DATASETS, SEED, iter_outputs, split_and_scale
import model as _model  # noqa: F401  - required so pickle can resolve the model class

OUT_DIR = "results_comparison"
MODELS_DIR = "trained_models"
MODEL_MODE = "forward_once"  # Mode used when training/saving models
SAVE_MODE = "forward_forward"  # Mode to use when saving results for comparison
N_RUNS = 5


def load_model(dname: str, oname: str):
    path = os.path.join(MODELS_DIR, f"{dname}_{oname.replace(' ', '_')}_{MODEL_MODE}.pkl")
    if not os.path.exists(path):
        print(f"  [WARNING] Model not found: {path}")
        return None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  [LOADED] {path}  (best epoch {bundle['best_epoch']}, {bundle['arch']}, "
          f"active depth {bundle['active_depth']})")
    return bundle["model"]


def evaluate(net, X, y, run: int):
    _, _, X_te, y_te_std, ym, ys = split_and_scale(X, y, SEED + run)
    pred = net.predict(X_te) * ys + ym
    true = y_te_std * ys + ym
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def main(args) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 62}\n  Dataset: {dname}\n{'=' * 62}")
        X, Y = loader()

        for y, oname in iter_outputs(Y, onames):
            tag = f"{dname}_{oname.replace(' ', '_')}"
            net = load_model(dname, oname)
            if net is None:
                print(f"  [forward_forward] {tag}: SKIPPED (model not found)")
                continue

            rows = [evaluate(net, X, y, run) for run in range(args.runs)]
            for run, (mae, rmse) in enumerate(rows):
                print(f"  [forward_forward] {tag} run {run}: MAE={mae:.4f}  RMSE={rmse:.4f}")

            df = pd.DataFrame(rows, columns=["MAE", "RMSE"])
            df.loc["mean"] = df.mean()
            path = os.path.join(OUT_DIR, f"{tag}_metrics_{SAVE_MODE}.csv")
            df.to_csv(path, index=True, index_label="index")
            print(f"  [forward_forward] Metrics saved to {path} "
                  f"(mean MAE={df.loc['mean', 'MAE']:.4f}, "
                  f"mean RMSE={df.loc['mean', 'RMSE']:.4f})")


def parse_args():
    ap = argparse.ArgumentParser(prog="predict",
                                 description="Evaluate trained LRC models (MAE/RMSE).")
    ap.add_argument("--runs", type=int, default=N_RUNS,
                    help=f"number of re-split evaluation runs (default: {N_RUNS})")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
