"""
train.py - greedy layer-wise Forward-Forward training
=====================================================
Script #2 of 3.  Reads the ``data/<tag>_ff.npz`` files written by
``generate_data.py`` and trains ``model.ResidualGoodnessFF`` one layer at a
time: train layer ``l`` on its contrastive goodness objective (true residual
vs. every other candidate value of the same input), keep the checkpoint with
the best validation readout, freeze it, read out its prediction as the
goodness-weighted mean over candidate values, subtract it from the target to
get the next layer's residual, continue.  Nothing is propagated backwards.

The per-layer checkpoint and the cascade depth used at inference are picked
on the validation split that ``generate_data.py`` carved out of the training
data.

Output:
  trained_models/<tag>_forward_forward.pkl
  results/<tag>_training.png   (goodness landscape of layer 1 + depth profile)

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 60
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_data import DATA_DIR, DATASETS, SEED
from model import ResidualGoodnessFF
from perf_tracker import PerfRun, count_flops, peak_bytes

HIDDEN = (64, 32, 16)
EPOCHS = 100             # per layer
BATCH = 32
LR = 3e-3
N_BUMPS = 16
N_GRID = 41
SHARPNESS = 4.0          # inverse temperature of the softmax over candidate goodness
WEIGHT_DECAY = 1.0       # per epoch
EVAL_EVERY = 5           # epochs between validation checkpoints

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "ff_residual_goodness_landscape"
MODE = "forward_forward"


def advance(model, level: int, ctx, residual, X):
    """Subtract layer ``level``'s calibrated readout and build the next layer's context."""
    layer = model.layers[level]
    z_ctx = model._z_ctx(layer, ctx)
    residual = residual - (layer.gain * model.readout(level, z_ctx) + layer.offset)
    return residual, model.next_context(layer, z_ctx, X)


def freeze_layer(model, level: int, ctx, residual, X_fit):
    """Calibrate layer ``level`` on the training residual and hand residual/context on."""
    layer = model.layers[level]
    model.calibrate(layer, model.readout(level, model._z_ctx(layer, ctx)), residual)
    return advance(model, level, ctx, residual, X_fit)


def _quiet_train_layer(model, level, ctx, residual, cfg, epochs):
    with contextlib.redirect_stdout(io.StringIO()):
        model.train_layer(level, ctx, residual, cfg.lr, epochs, len(ctx),
                          np.random.default_rng(0))


def probe_layer_training(model, level, ctx, residual, cfg, m: int):
    """FLOPs of one update on ``m`` rows (two-epoch minus one-epoch cost), the per-row
    setup cost (two-hot targets) and the peak heap of a one-batch call."""
    args = (model, level, ctx[:m], residual[:m], cfg)
    one = count_flops(_quiet_train_layer, *args, 1)
    two = count_flops(_quiet_train_layer, *args, 2)
    step = two - one
    return step, (one - step) / m, peak_bytes(_quiet_train_layer, *args, 1)


def split_tag(tag: str):
    """``<Dataset>_<Target>`` -> (dataset, target), resolved against the known datasets."""
    for dname, _, onames in DATASETS:
        for oname in onames:
            if tag == f"{dname}_{oname.replace(' ', '_')}":
                return dname, oname
    return tag, "target"


def train_one(data, tag: str, cfg) -> dict:
    X_fit = data["X_train"]
    y_fit = data["y_train_pos"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    model = ResidualGoodnessFF(
        in_size=X_fit.shape[1], hidden=cfg.hidden, n_bumps=cfg.n_bumps,
        n_grid=cfg.n_grid, sharpness=cfg.sharpness,
        weight_decay=cfg.weight_decay, seed=SEED)
    model.set_steps_per_epoch(int(np.ceil(len(X_fit) / cfg.batch)))
    rng = np.random.default_rng(SEED + 2)

    arch = f"{X_fit.shape[1]}(+{cfg.n_bumps} bumps)->" + "->".join(str(h) for h in cfg.hidden)
    print(f"\n  [{tag}]  {arch}  |  fit={len(X_fit)} val={len(X_val)} test={len(X_te)}")

    ctx, residual = X_fit, y_fit.copy()
    ctx_val, residual_val = X_val, y_val.copy()
    t0 = time.time()

    # FLOPs are measured on one representative unit and multiplied by how often it ran
    dname, oname = split_tag(tag)
    perf = PerfRun(PROJECT, dname, oname, MODE, arch, progress_unit="layer",
                   data=(X_fit, y_fit, X_val, y_val, X_te, y_te))
    n, rem = len(X_fit), len(X_fit) % cfg.batch
    k = min(32, len(X_val))
    peak = {"train_step": 0}
    n_updates = 0
    n_evals = len(model.eval_epochs(cfg.epochs, cfg.eval_every))

    for level in range(len(cfg.hidden)):
        model.add_layer(residual)

        # an epoch is n // batch full batches plus one remainder batch (skipped if < 2 rows)
        for m, count in ((cfg.batch, n // cfg.batch), (rem, int(rem >= 2))):
            if not count:
                continue
            step, setup_per_row, step_peak = probe_layer_training(
                model, level, ctx, residual, cfg, min(m, n))
            perf.add("train", step, count * cfg.epochs)
            if m == cfg.batch or n < cfg.batch:
                perf.add("train", setup_per_row, n)
            n_updates += count * cfg.epochs
            peak["train_step"] = max(peak["train_step"], step_peak)

        checkpoint = count_flops(lambda mdl, c, r: mdl.layer_mse(level, c, r),
                                 model, ctx_val[:k], residual_val[:k])
        perf.add("checkpoint", checkpoint / k, n_evals * len(X_val))

        model.train_layer(level, ctx, residual, cfg.lr, cfg.epochs, cfg.batch, rng,
                          log_every=max(1, cfg.epochs // 4), val=(ctx_val, residual_val),
                          eval_every=cfg.eval_every)

        freeze = count_flops(lambda mdl, c, r, xf: freeze_layer(mdl, level, c, r, xf),
                             model, ctx[:k], residual[:k], X_fit[:k])
        perf.add("freeze", freeze / k, n)
        residual, ctx = freeze_layer(model, level, ctx, residual, X_fit)
        if level + 1 < len(cfg.hidden):
            to_val = count_flops(lambda mdl, c, r, xv: advance(mdl, level, c, r, xv),
                                 model, ctx_val[:k], residual_val[:k], X_val[:k])
            perf.add("checkpoint", to_val / k, len(X_val))
            residual_val, ctx_val = advance(model, level, ctx_val, residual_val, X_val)
        perf.end_epoch(level + 1)
        layer = model.layers[level]
        print(f"  -> Layer {level + 1} frozen  gain={layer.gain:.3f}  offset={layer.offset:+.3f}"
              f"  residual MSE (train)={float(np.mean(residual ** 2)):.4f}")

    depth = model.select_depth(X_val, y_val)
    profile = model.depth_profile(X_te, y_te)
    depth_row = count_flops(lambda mdl, xb, yb: mdl.depth_profile(xb, yb),
                            model, X_val[:k], y_val[:k]) / k
    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    # depth selection + test profile + val profile (printed below) + test prediction
    perf.add("eval", depth_row, 2 * len(X_val) + len(X_te))
    perf.add("eval", infer, len(X_te))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    print(f"  -> active depth {depth}/{len(cfg.hidden)}  val MSE={model.depth_profile(X_val, y_val)[depth - 1]:.4f}"
          f"  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)")
    print("     cumulative test MSE after layer: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile)))

    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)
    perf.finish(model, inference=infer, peak=peak,
                extra={"active_depth": depth, "epochs_per_layer": cfg.epochs,
                       "n_updates": n_updates, "batch_size": cfg.batch})

    return {"model": model, "profile": profile, "arch": arch,
            "active_depth": depth, "test_mse": test_mse,
            "X_val": X_val, "y_val": y_val}


def save_outputs(res: dict, tag: str) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"],
                     "active_depth": res["active_depth"]}, f)

    X_val, y_val = res["X_val"], res["y_val"]
    show = min(5, len(X_val))
    layer = model.layers[0]
    z_ctx = model._z_ctx(layer, X_val[:show])
    goodness = model.goodness_grid(0, z_ctx)
    pred = layer.gain * model.readout(0, z_ctx) + layer.offset

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Residual Goodness Landscape - {tag}", fontsize=13, fontweight="bold")
    for i in range(show):
        line, = ax1.plot(layer.grid, goodness[i], lw=1.5, alpha=0.9)
        ax1.axvline(y_val[i], color=line.get_color(), ls=":", lw=1.2)
        ax1.plot(pred[i], 0.0, marker="^", ms=9, color=line.get_color(), clip_on=False)
    ax1.set_xlabel("Kandidatenwert (standardisiert)")
    ax1.set_ylabel("Goodness  mean(h^2)")
    ax1.set_title("Layer 1: Goodness ueber Kandidaten\n(gepunktet: wahrer Wert, Dreieck: Vorhersage)",
                  fontsize=10)
    ax1.grid(True, alpha=0.3)

    depth = np.arange(1, len(res["profile"]) + 1)
    ax2.plot(depth, res["profile"], "o-", color="#06d6a0", lw=1.8)
    ax2.axvline(res["active_depth"], color="gray", lw=1.0, alpha=0.7)
    ax2.set_xticks(depth)
    ax2.set_xlabel("Kaskade abgeschnitten nach Layer")
    ax2.set_ylabel("Test-MSE (standardisiert)")
    ax2.set_title(f"Residual-Kaskade  (aktive Tiefe: {res['active_depth']})", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training.png"), dpi=150)
    plt.close(fig)
    print(f"  -> gespeichert: {MODELS_DIR}/{tag}_{MODE}.pkl  und  {OUT_DIR}/{tag}_training.png")


def main(cfg) -> None:
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*_ff.npz")))
    if not paths:
        raise FileNotFoundError(f"No *_ff.npz in {DATA_DIR}/ - run generate_data.py first")
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - residual goodness landscape")
    print(f"  hidden={cfg.hidden}  bumps={cfg.n_bumps}  grid={cfg.n_grid}")
    print(f"  epochs/layer={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr} (cosine)  "
          f"sharpness={cfg.sharpness}  weight_decay={cfg.weight_decay}/epoch  "
          f"val checkpoint every {cfg.eval_every} epochs")
    print("=" * 66)

    for path in paths:
        tag = os.path.basename(path)[: -len("_ff.npz")]
        if wanted and not any(tag.startswith(d) for d in wanted):
            continue
        print(f"\n{'=' * 66}\n  Dataset: {tag}\n{'=' * 66}")
        with np.load(path) as data:
            res = train_one(data, tag, cfg)
        save_outputs(res, tag)

    print(f"\n{'=' * 66}\n  Fertig. Modelle in {MODELS_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train",
                                 description="Greedy layer-wise FF training of the cascade.")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset/output tags (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs per layer")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--n-bumps", type=int, default=N_BUMPS,
                    help="width of the Gaussian population code of the candidate value")
    ap.add_argument("--n-grid", type=int, default=N_GRID,
                    help="number of candidate values contrasted in training and scored at inference")
    ap.add_argument("--sharpness", type=float, default=SHARPNESS,
                    help="inverse temperature of the softmax over candidate goodness")
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY,
                    help="epochs between validation checkpoints of a layer")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
