"""
train.py - greedy layer-wise Forward-Forward training
=====================================================
Script #2 of 3.  Reads the ``data/<tag>_ff.npz`` files written by
``generate_data.py`` and trains ``model.ResidualGoodnessFF`` one layer at a
time: train layer ``l`` on its contrastive goodness objective (true residual
vs. every other candidate value of the same input) for a
fixed number of epochs, freeze it, read out its prediction as the
goodness-weighted mean over candidate values, subtract it from the target to
get the next layer's residual, continue.  Nothing is propagated backwards.
Inference uses all layers; the validation split that ``generate_data.py``
carved out of the training data is only reported.

Output:
  trained_models/<tag>_forward_forward.pkl
  results/<tag>_training.png   (goodness landscape of layer 1 + depth profile)
  performance/                 (FLOPs / memory, see perf_tracker.py)

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 60
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_data import DATA_DIR, DATASETS, SEED, seed_list, seed_suffix
from model import ResidualGoodnessFF
from perf_tracker import PerfRun, count_flops, peak_bytes

HIDDEN = (64, 32, 16)
EPOCHS = 100             # per layer
BATCH = 32
LR = 3e-3
N_BUMPS = 16
N_GRID = 41
SHARPNESS = 4.0          # inverse temperature of the softmax over candidate goodness

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "ff_residual_goodness_landscape"
MODE = "forward_forward"


def split_tag(tag: str):
    """``<Dataset>_<Target>`` -> (dataset, target), resolved against the known datasets."""
    for dname, _, onames in DATASETS:
        for oname in onames:
            if tag == f"{dname}_{oname.replace(' ', '_')}":
                return dname, oname
    return tag, "target"


def train_one(data, tag: str, cfg, seed: int = SEED) -> dict:
    X_fit = data["X_train"]
    y_fit = data["y_train_pos"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    model = ResidualGoodnessFF(
        in_size=X_fit.shape[1], hidden=cfg.hidden, n_bumps=cfg.n_bumps,
        n_grid=cfg.n_grid, sharpness=cfg.sharpness, seed=seed)
    rng = np.random.default_rng(seed + 2)

    arch = f"{X_fit.shape[1]}(+{cfg.n_bumps} bumps)->" + "->".join(str(h) for h in cfg.hidden)
    print(f"\n  [{tag}]  {arch}  |  fit={len(X_fit)} val={len(X_val)} test={len(X_te)}")

    ctx, residual = X_fit, y_fit.copy()
    t0 = time.time()

    # FLOPs are measured on one representative unit and multiplied by how often it ran
    dname, oname = split_tag(tag)
    perf = PerfRun(PROJECT, dname, oname, MODE, arch, progress_unit="layer",
                   data=(X_fit, y_fit, X_val, y_val, X_te, y_te))
    n, b = len(X_fit), min(cfg.batch, len(X_fit))
    k = min(32, len(X_val))
    steps = n // cfg.batch * cfg.epochs          # incomplete last batch of an epoch is dropped
    peak = {"train_step": 0}

    for level in range(len(cfg.hidden)):
        layer = model.add_layer(residual)

        k_b = layer.nearest(residual[:b])
        step = lambda mdl, c, kk: mdl.train_step(mdl.layers[level], c, kk, cfg.lr)  # noqa: E731
        perf.add("train", count_flops(step, model, ctx[:b], k_b), steps)
        perf.add("train", count_flops(layer.nearest, residual[:b]) / b, n)
        peak["train_step"] = max(peak["train_step"], peak_bytes(step, model, ctx[:b], k_b))

        model.train_layer(level, ctx, residual, cfg.lr, cfg.epochs, cfg.batch, rng,
                          log_every=max(1, cfg.epochs // 4))

        advance = lambda mdl, c, r, x: mdl.advance(level, c, r, x)  # noqa: E731
        perf.add("freeze", count_flops(advance, model, ctx[:k], residual[:k], X_fit[:k]) / k, n)
        residual, ctx = model.advance(level, ctx, residual, X_fit)
        perf.end_epoch(level + 1)
        print(f"  -> Layer {level + 1} frozen  residual MSE (train)={float(np.mean(residual ** 2)):.4f}")

    depth = model.active_depth
    profile = model.depth_profile(X_te, y_te)
    depth_row = count_flops(lambda mdl, xb, yb: mdl.depth_profile(xb, yb),
                            model, X_val[:k], y_val[:k]) / k
    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    # test profile + val profile (printed below) + test prediction
    perf.add("eval", depth_row, len(X_val) + len(X_te))
    perf.add("eval", infer, len(X_te))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    print(f"  -> active depth {depth}/{len(cfg.hidden)}  val MSE={model.depth_profile(X_val, y_val)[depth - 1]:.4f}"
          f"  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)")
    print("     cumulative test MSE after layer: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile)))

    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)
    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(model, inference=infer, peak=peak,
                    extra={"active_depth": depth, "epochs_per_layer": cfg.epochs,
                           "n_updates": steps * len(cfg.hidden), "batch_size": cfg.batch})

    return {"model": model, "profile": profile, "arch": arch,
            "active_depth": depth, "test_mse": test_mse,
            "X_val": X_val, "y_val": y_val}


def save_outputs(res: dict, tag: str, seed: int = SEED) -> None:
    sfx = seed_suffix(seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}{sfx}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"],
                     "active_depth": res["active_depth"]}, f)

    X_val, y_val = res["X_val"], res["y_val"]
    show = min(5, len(X_val))
    layer = model.layers[0]
    z_ctx = model._z_ctx(layer, X_val[:show])
    goodness = model.goodness_grid(0, z_ctx)
    pred = model.readout(0, z_ctx)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Residual Goodness Landscape - {tag}", fontsize=13, fontweight="bold")
    for i in range(show):
        line, = ax1.plot(layer.grid, goodness[i], lw=1.5, alpha=0.9)
        ax1.axvline(y_val[i], color=line.get_color(), ls=":", lw=1.2)
        ax1.plot(pred[i], 0.0, marker="^", ms=9, color=line.get_color(), clip_on=False)
    ax1.set_xlabel("Candidate value (standardized)")
    ax1.set_ylabel("Goodness  mean(h^2)")
    ax1.set_title("Layer 1: goodness over candidates\n(dotted: true value, triangle: prediction)",
                  fontsize=10)
    ax1.grid(True, alpha=0.3)

    depth = np.arange(1, len(res["profile"]) + 1)
    ax2.plot(depth, res["profile"], "o-", color="#06d6a0", lw=1.8)
    ax2.axvline(res["active_depth"], color="gray", lw=1.0, alpha=0.7)
    ax2.set_xticks(depth)
    ax2.set_xlabel("Cascade truncated after layer")
    ax2.set_ylabel("Test MSE (standardized)")
    ax2.set_title(f"Residual cascade  (active depth: {res['active_depth']})", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"  -> saved: {MODELS_DIR}/{tag}_{MODE}{sfx}.pkl  and  {OUT_DIR}/{tag}_training{sfx}.png")


def main(cfg) -> None:
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*_ff.npz")))
    if not paths:
        raise FileNotFoundError(f"No *_ff.npz in {DATA_DIR}/ - run generate_data.py first")
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - residual goodness landscape")
    print(f"  hidden={cfg.hidden}  bumps={cfg.n_bumps}  grid={cfg.n_grid}")
    print(f"  epochs/layer={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr} (Adam, constant)  "
          f"sharpness={cfg.sharpness}")
    print("=" * 66)

    for path in paths:
        tag = os.path.basename(path)[: -len("_ff.npz")]
        if wanted and not any(tag.startswith(d) for d in wanted):
            continue
        print(f"\n{'=' * 66}\n  Dataset: {tag}\n{'=' * 66}")
        for seed in seed_list(cfg.seeds):
            seed_path = path[: -len(".npz")] + seed_suffix(seed) + ".npz"
            if not os.path.exists(seed_path):
                print(f"  [WARNING] {seed_path} missing - run generate_data.py --seeds {cfg.seeds}")
                continue
            print(f"\n  --- seed {seed} ({cfg.seeds} seed(s) in total) ---")
            with np.load(seed_path) as data:
                res = train_one(data, tag, cfg, seed)
            save_outputs(res, tag, seed)

    print(f"\n{'=' * 66}\n  Done. Models in {MODELS_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train",
                                 description="Greedy layer-wise FF training of the cascade.")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset/output tags (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs per layer")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
                         "its own split; needs generate_data.py --seeds N (default: 1)")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--n-bumps", type=int, default=N_BUMPS,
                    help="width of the Gaussian population code of the candidate value")
    ap.add_argument("--n-grid", type=int, default=N_GRID,
                    help="number of candidate values contrasted in training and scored at inference")
    ap.add_argument("--sharpness", type=float, default=SHARPNESS,
                    help="inverse temperature of the softmax over candidate goodness")
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
