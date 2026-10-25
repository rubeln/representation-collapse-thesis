"""
train.py - fit the Local Residual Cascade on the regression benchmarks
======================================================================
Trains one forward-only model (``model.LocalResidualCascade``) per
dataset/target, keeps the checkpoint with the lowest *validation* MSE
(the validation split is carved out of the training portion, so the test
split stays untouched during model selection) and writes it to
``trained_models/<Dataset>_<Target>_forward_once.pkl``.

Metrics are only *evaluated* here; use ``predict.py`` to produce the
comparable ``*_metrics_forward_once.csv`` files without retraining.

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 150
    python3 train.py --lr 3e-3 --batch 32 --hidden 64,32,16
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets import DATASETS, SEED, iter_outputs, split_and_scale
from model import LocalResidualCascade

HIDDEN = (64, 32, 16)
EPOCHS = 200
BATCH = 32
LR = 3e-3
LR_FLOOR = 0.05          # cosine decay target, as a fraction of LR
VAL_FRACTION = 0.125     # of the training portion -> 10 % of the full dataset
PATIENCE = 60
LEAK = 0.1
SHRINK = 1.0
LAMBDA_VAR = 0.1
LAMBDA_COV = 0.01
REG_CAP = 0.3            # anti-collapse gradient <= REG_CAP x local task gradient
WEIGHT_DECAY = 10.0      # per epoch, not per update

OUT_DIR = "results_comparison"
MODELS_DIR = "trained_models"
MODE = "forward_once"    # file-name suffix, kept for cross-project comparability


def _mse(model, X, y) -> float:
    return float(np.mean((model.predict(X) - y) ** 2))


def train_one(X, y, dname: str, oname: str, cfg) -> dict:
    X_tr, y_tr, X_te, y_te, ym, ys = split_and_scale(X, y, SEED)

    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    X_val, y_val = X_tr[order[:n_val]], y_tr[order[:n_val]]
    X_fit, y_fit = X_tr[order[n_val:]], y_tr[order[n_val:]]

    model = LocalResidualCascade(
        in_size=X_fit.shape[1], hidden=cfg.hidden, leak=cfg.leak, shrink=cfg.shrink,
        lambda_var=cfg.lambda_var, lambda_cov=cfg.lambda_cov, reg_cap=cfg.reg_cap,
        weight_decay=cfg.weight_decay, seed=SEED)
    model.set_steps_per_epoch(int(np.ceil(len(X_fit) / cfg.batch)))

    arch = f"{X_fit.shape[1]}->" + "->".join(str(h) for h in cfg.hidden)
    print(f"\n  [{dname}/{oname}]  {arch}  |  fit={len(X_fit)} val={len(X_val)} test={len(X_te)}")

    hist = {"train": [], "val": [], "test": []}
    best = {"val": float("inf"), "epoch": 0, "state": copy.deepcopy(model)}
    t0 = time.time()

    for ep in range(1, cfg.epochs + 1):
        lr = cfg.lr * (LR_FLOOR + (1.0 - LR_FLOOR) *
                       0.5 * (1.0 + np.cos(np.pi * (ep - 1) / cfg.epochs)))
        perm = rng.permutation(len(X_fit))
        for start in range(0, len(perm), cfg.batch):
            idx = perm[start:start + cfg.batch]
            if len(idx) < 2:
                continue
            model.train_batch(X_fit[idx], y_fit[idx], lr)

        # how many cascade terms to trust is itself selected on the validation split
        depth = model.select_depth(X_val, y_val)
        hist["train"].append(_mse(model, X_fit, y_fit))
        hist["val"].append(_mse(model, X_val, y_val))
        hist["test"].append(_mse(model, X_te, y_te))

        if hist["val"][-1] < best["val"] - 1e-6:
            best = {"val": hist["val"][-1], "epoch": ep, "state": copy.deepcopy(model)}
        if ep == 1 or ep % 25 == 0 or ep == cfg.epochs:
            print(f"    ep {ep:>3d}/{cfg.epochs}  lr={lr:.2e}  depth={depth}  "
                  f"train={hist['train'][-1]:.4f}  val={hist['val'][-1]:.4f}  "
                  f"test={hist['test'][-1]:.4f}")
        if ep - best["epoch"] >= cfg.patience:
            print(f"    early stop at epoch {ep} (no val improvement for {cfg.patience} epochs)")
            break

    best_model = best["state"]
    profile = best_model.depth_profile(X_te, y_te)
    print(f"  -> best epoch {best['epoch']}  depth={best_model.active_depth}  "
          f"val MSE={best['val']:.4f}  test MSE={_mse(best_model, X_te, y_te):.4f}  "
          f"({time.time() - t0:.1f}s)")
    print("     cumulative test MSE after layer: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile)))

    return {"model": best_model, "hist": hist, "profile": profile,
            "best_epoch": best["epoch"], "arch": arch,
            "active_depth": best_model.active_depth,
            "y_mean": ym, "y_std": ys}


def save_outputs(res: dict, dname: str, oname: str) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{dname}_{oname.replace(' ', '_')}"

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}.pkl"), "wb") as f:
        pickle.dump({"model": res["model"], "best_epoch": res["best_epoch"],
                     "arch": res["arch"], "active_depth": res["active_depth"],
                     "y_mean": res["y_mean"], "y_std": res["y_std"]}, f)

    hist, profile = res["hist"], res["profile"]
    eps = range(1, len(hist["train"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Local Residual Cascade - {dname} ({oname})", fontsize=13, fontweight="bold")

    ax1.plot(eps, hist["train"], color="#3a86ff", lw=1.6, label="Train")
    ax1.plot(eps, hist["val"], color="#8338ec", lw=1.6, ls="--", label="Validation")
    ax1.plot(eps, hist["test"], color="#ff6b6b", lw=1.6, ls=":", label="Test")
    ax1.axvline(res["best_epoch"], color="gray", lw=1.0, alpha=0.7)
    ax1.set_xlabel("Epoche")
    ax1.set_ylabel("MSE (standardisierte Zielwerte)")
    ax1.set_title(f"Architektur: {res['arch']}  |  best epoch {res['best_epoch']}", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    depth = np.arange(1, len(profile) + 1)
    ax2.plot(depth, profile, "o-", color="#06d6a0", lw=1.8)
    ax2.axvline(res["active_depth"], color="gray", lw=1.0, alpha=0.7)
    ax2.set_xticks(depth)
    ax2.set_xlabel("Kaskade abgeschnitten nach Layer")
    ax2.set_ylabel("Test-MSE")
    ax2.set_title(f"Tragen tiefe Layer noch bei?  (aktive Tiefe: {res['active_depth']})",
                  fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_mse.png"), dpi=150)
    plt.close(fig)
    print(f"  -> gespeichert: {MODELS_DIR}/{tag}_{MODE}.pkl  und  {OUT_DIR}/{tag}_mse.png")


def main(cfg) -> None:
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Local Residual Cascade - forward-only regression benchmark")
    print(f"  hidden={cfg.hidden}  epochs={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr}")
    print(f"  shrink={cfg.shrink}  lambda_var={cfg.lambda_var}  lambda_cov={cfg.lambda_cov}"
          f"  reg_cap={cfg.reg_cap}  weight_decay={cfg.weight_decay}/epoch")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Datensatz: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            res = train_one(X, y, dname, oname, cfg)
            save_outputs(res, dname, oname)

    print(f"\n{'=' * 66}\n  Fertig. Modelle in {MODELS_DIR}/, Plots in {OUT_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train", description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--leak", type=float, default=LEAK)
    ap.add_argument("--shrink", type=float, default=SHRINK,
                    help="boosting-style damping of each layer's contribution (l > 0)")
    ap.add_argument("--lambda-var", type=float, default=LAMBDA_VAR,
                    help="weight of the local variance hinge (anti-collapse)")
    ap.add_argument("--lambda-cov", type=float, default=LAMBDA_COV,
                    help="weight of the local covariance penalty (anti-collapse)")
    ap.add_argument("--reg-cap", type=float, default=REG_CAP,
                    help="cap of the anti-collapse gradient relative to the task gradient")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                    help="decoupled weight decay per epoch on W and the head weights")
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
