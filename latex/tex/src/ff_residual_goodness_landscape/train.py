"""
train.py - simultaneous local Forward-Forward training (no frozen layers)
=========================================================================
Script #2 of 3.  Reads the ``data/<tag>_ff.npz`` files written by
``generate_data.py`` and trains ``model.ResidualGoodnessFF``.  All layers are
trained at the same time in one epoch loop and none is ever frozen: for every
mini-batch each layer is updated from its own contrastive goodness objective
(true residual vs. every other candidate value of the same input), using the
current output of the layers below it as context and the residual they currently
leave unexplained as target.  Context and target are constants for the layer
(stop-gradient), so nothing is propagated backwards; they are, however,
non-stationary because the layers below keep learning.  At the start of every
epoch each layer's candidate range is re-fitted to its current residual.
Inference uses all layers (goodness-weighted mean over candidate values,
summed over the cascade).  The fit set is the whole 80 % training portion
(``X_train`` and ``X_val`` of the npz file put together, same standardisation, same
test split), matching what Adam-Base / FF-Base / FF-RCT see; nothing is selected on
held-out data and no validation loss is computed.

Controls (all off by default, they do not change the main method)
------------------------------------------------------------------
``--val-split``      the former protocol: carve the validation part ``generate_data.py`` produced out of the fit set and
                     only report its loss (it never selects anything).  The fit set is then the training portion minus
                     that holdout.  Mode suffix ``_val``.
``--variant noresidual``  RGL-NoResidual: every layer is trained on ``y`` instead of the residual cascade target,
                     output = mean of the layer readouts (``--noresidual-readout last``: final layer's readout).
``--variant noskip``      RGL-NoSkip: layers > 1 get only the previous layer's output, not the raw input ``x``.
``--variant noresidual_noskip``  RGL-NoResidual-NoSkip: both of the above at once (no residual targets, no raw input).
The ablations fit on the whole training portion like the main method.  Each combination writes its own files
(``<tag>_forward_forward[_<variant>][_val][_s<seed>].pkl``, performance row with that ``mode``) next to the main
method's and never overwrites them, see ``model.variant_mode``.

Output:
  trained_models/<tag>_<mode>.pkl       (<mode> = forward_forward, ..._noresidual, ..._noskip, ..._noresidual_noskip,
                                         forward_forward_val)
  results/<tag>_training.png   (goodness landscape of layer 1 + depth profile)
  performance/                 (FLOPs / memory, see perf_tracker.py)

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 60
    python3 train.py --seeds 3 --val-split
    python3 train.py --seeds 3 --variant noresidual
    python3 train.py --seeds 3 --variant noresidual_noskip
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
from model import (
    LR_MIN,
    NORESIDUAL_READOUTS,
    VARIANTS,
    ResidualGoodnessFF,
    cosine_lr,
    variant_mode,
)
from perf_tracker import PerfRun, count_flops, peak_bytes

HIDDEN = (64, 32, 16)
EPOCHS = 200  # every layer is trained in each of these epochs (simultaneously)
BATCH = 32
LR = 3e-3
N_BUMPS = 16
N_GRID = 41
SHARPNESS = 4.0  # inverse temperature of the softmax over candidate goodness

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "ff_residual_goodness_landscape"
MODE = "forward_forward"  # the main method; controls get a suffix, see model.variant_mode


def run_mode(cfg) -> str:
    """File-name suffix / performance ``mode`` of the run described by ``cfg`` (``MODE`` for the main method)."""
    return variant_mode(cfg.variant, cfg.val_split)


def split_tag(tag: str):
    """``<Dataset>_<Target>`` -> (dataset, target), resolved against the known datasets."""
    for dname, _, onames in DATASETS:
        for oname in onames:
            if tag == f"{dname}_{oname.replace(' ', '_')}":
                return dname, oname
    return tag, "target"


def train_one(data, tag: str, cfg, seed: int = SEED) -> dict:
    use_val = cfg.val_split
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    if use_val:  # control: the validation part is carved out of the fit set and only reported
        X_fit, y_fit = data["X_train"], data["y_train_pos"]
    else:  # main protocol: the whole 80 % training portion (same scaling, the test split is untouched)
        X_fit = np.concatenate((data["X_train"], X_val))
        y_fit = np.concatenate((data["y_train_pos"], y_val))
    residual, skip = VARIANTS[cfg.variant]
    mode = run_mode(cfg)

    model = ResidualGoodnessFF(
        in_size=X_fit.shape[1],
        hidden=cfg.hidden,
        n_bumps=cfg.n_bumps,
        n_grid=cfg.n_grid,
        sharpness=cfg.sharpness,
        seed=seed,
        residual=residual,
        skip=skip,
        noresidual_readout=cfg.noresidual_readout,
    )
    rng = np.random.default_rng(seed + 2)

    arch = f"{X_fit.shape[1]}(+{cfg.n_bumps} bumps)->" + "->".join(str(h) for h in cfg.hidden)
    sizes = f"fit={len(X_fit)} val={len(X_val) if use_val else 'unused'} test={len(X_te)}"
    print(f"\n  [{tag}]  {arch}  |  {sizes}  |  mode={mode}")

    model.init_layers(X_fit, y_fit)  # all layers exist from the start; none is ever frozen
    n_layers = len(model.layers)
    t0 = time.time()

    # FLOPs are measured on one representative unit and multiplied by how often it ran
    dname, oname = split_tag(tag)
    perf = PerfRun(
        PROJECT,
        dname,
        oname,
        mode,
        arch,
        progress_unit="epoch",
        data=(X_fit, y_fit, X_val, y_val, X_te, y_te) if use_val else (X_fit, y_fit, X_te, y_te),
    )
    n, b = len(X_fit), min(cfg.batch, len(X_fit))
    k = min(32, n)
    steps_per_epoch = -(-n // b)  # ceil: the incomplete last batch is processed too
    last_b = n - (steps_per_epoch - 1) * b  # its size (== b when n is a multiple of b)
    steps = steps_per_epoch * cfg.epochs

    step = lambda mdl, xb, yb: mdl.train_batch(xb, yb, cfg.lr)  # noqa: E731  (all layers, one mini-batch)
    step_flops = count_flops(step, model, X_fit[:b], y_fit[:b])
    last_flops = count_flops(step, model, X_fit[:last_b], y_fit[:last_b]) if last_b != b else step_flops
    # per epoch the candidate ranges are re-fitted: one forward pass of the fit set through the cascade
    # (the quantile fit itself is not counted, like sorting elsewhere)
    refresh_flops = (
        count_flops(lambda mdl, xb, yb: mdl.cascade_targets(xb, yb), model, X_fit[:k], y_fit[:k])
        / k
    )
    peak = {"train_step": peak_bytes(step, model, X_fit[:b], y_fit[:b])}

    log_every = max(1, cfg.epochs // 4)
    for ep in range(1, cfg.epochs + 1):
        lr = cosine_lr(ep - 1, cfg.epochs, cfg.lr, LR_MIN)
        loss = model.train_epoch(X_fit, y_fit, lr, cfg.batch, rng)
        perf.add("train", step_flops, steps_per_epoch - 1)
        perf.add("train", last_flops, 1)
        perf.add("refresh", refresh_flops, n)
        perf.end_epoch(ep)
        if ep == 1 or ep % log_every == 0 or ep == cfg.epochs:
            print(
                f"    epoch {ep:>3d}/{cfg.epochs}  loss per layer: "
                + "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(loss))
            )
    print(
        "  -> all layers trained simultaneously, none frozen.  train MSE of the cascade after layer: "
        + "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(model.depth_profile(X_fit, y_fit)))
    )

    depth = model.active_depth
    profile = model.depth_profile(X_te, y_te)
    # per-row cost of ``depth_profile`` (data independent); probed on validation rows, or on fit rows when the
    # validation part is not used so that no held-out data is touched
    X_pr, y_pr = (X_val, y_val) if use_val else (X_fit, y_fit)
    k_pr = min(32, len(X_pr))
    depth_row = (
        count_flops(lambda mdl, xb, yb: mdl.depth_profile(xb, yb), model, X_pr[:k_pr], y_pr[:k_pr])
        / k_pr
    )
    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    # test profile (+ val profile printed below, only with a validation split) + test prediction
    perf.add("eval", depth_row, (len(X_val) if use_val else 0) + len(X_te))
    perf.add("eval", infer, len(X_te))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    val_txt = f"  val MSE={model.depth_profile(X_val, y_val)[depth - 1]:.4f}" if use_val else ""
    print(
        f"  -> active depth {depth}/{len(cfg.hidden)}{val_txt}"
        f"  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)"
    )
    print(
        "     cumulative test MSE after layer: "
        + "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile))
    )

    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)
    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(
            model,
            inference=infer,
            peak=peak,
            extra={
                "active_depth": depth,
                "epochs": cfg.epochs,
                "n_updates": steps * n_layers,  # layer updates (every step updates all layers)
                "update_steps": steps,  # simultaneous optimiser steps
                "batch_size": cfg.batch,
                "variant": cfg.variant,
                "use_val_split": int(use_val),
                "n_fit": n,
                "noresidual_readout": cfg.noresidual_readout if not residual else "",
            },
        )

    # diagnostic plot data: validation rows if there are any, otherwise rows of the fit set (never the test set)
    X_diag, y_diag = (X_val, y_val) if use_val else (X_fit, y_fit)
    return {
        "model": model,
        "profile": profile,
        "arch": arch,
        "active_depth": depth,
        "test_mse": test_mse,
        "X_diag": X_diag,
        "y_diag": y_diag,
        "diag_name": "validation" if use_val else "training",
        "mode": mode,
    }


def save_outputs(res: dict, tag: str, seed: int = SEED) -> None:
    sfx = seed_suffix(seed)
    mode = res["mode"]
    plot_sfx = mode[len(MODE) :]  # "" for the main method, "_val", "_noresidual", ...
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{mode}{sfx}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"], "active_depth": res["active_depth"]}, f)

    X_val, y_val = res["X_diag"], res["y_diag"]
    show = min(5, len(X_val))
    layer = model.layers[0]
    z_ctx = model._z_ctx(layer, X_val[:show])
    goodness = model.goodness_grid(0, z_ctx)
    pred = model.readout(0, z_ctx)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Residual Goodness Landscape ({mode}) - {tag}  [{res['diag_name']} samples]",
        fontsize=13,
        fontweight="bold",
    )
    for i in range(show):
        (line,) = ax1.plot(layer.grid, goodness[i], lw=1.5, alpha=0.9)
        ax1.axvline(y_val[i], color=line.get_color(), ls=":", lw=1.2)
        ax1.plot(pred[i], 0.0, marker="^", ms=9, color=line.get_color(), clip_on=False)
    ax1.set_xlabel("Candidate value (standardized)")
    ax1.set_ylabel("Goodness  mean(h^2)")
    ax1.set_title(
        "Layer 1: goodness over candidates\n(dotted: true value, triangle: prediction)", fontsize=10
    )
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
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training{plot_sfx}{sfx}.png"), dpi=150)
    plt.close(fig)
    print(
        f"  -> saved: {MODELS_DIR}/{tag}_{mode}{sfx}.pkl  and  "
        f"{OUT_DIR}/{tag}_training{plot_sfx}{sfx}.png"
    )


def main(cfg) -> None:
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*_ff.npz")))
    if not paths:
        raise FileNotFoundError(f"No *_ff.npz in {DATA_DIR}/ - run generate_data.py first")
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - residual goodness landscape")
    print(f"  hidden={cfg.hidden}  bumps={cfg.n_bumps}  grid={cfg.n_grid}")
    print(
        f"  epochs={cfg.epochs} (all layers simultaneously)  batch={cfg.batch}  "
        f"lr={cfg.lr}->{LR_MIN} (Adam, cosine decay)  sharpness={cfg.sharpness}"
    )
    residual, skip = VARIANTS[cfg.variant]
    print(
        f"  variant={cfg.variant} (residual targets={residual}, input skip={skip}"
        + (f", readout={cfg.noresidual_readout}" if not residual else "")
        + f")  fit set={'training minus validation holdout' if cfg.val_split else 'whole training portion (no validation split)'}"
        f"  mode={run_mode(cfg)}"
    )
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
    ap = argparse.ArgumentParser(
        prog="train",
        description="Simultaneous local FF training of the residual cascade (no layer is frozen).",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset/output tags (default: all)",
    )
    ap.add_argument(
        "--epochs", type=int, default=EPOCHS, help="epochs; every layer is updated in every epoch"
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
        "its own split; needs generate_data.py --seeds N (default: 1)",
    )
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR, help="peak learning rate of the cosine decay (down to 1e-4)")
    ap.add_argument(
        "--n-bumps",
        type=int,
        default=N_BUMPS,
        help="width of the Gaussian population code of the candidate value",
    )
    ap.add_argument(
        "--n-grid",
        type=int,
        default=N_GRID,
        help="number of candidate values contrasted in training and scored at inference",
    )
    ap.add_argument(
        "--sharpness",
        type=float,
        default=SHARPNESS,
        help="inverse temperature of the softmax over candidate goodness",
    )
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    ap.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default="rgl",
        help="rgl = main method; noresidual = every layer trained on y (RGL-NoResidual); "
        "noskip = layers > 1 without the raw input (RGL-NoSkip); noresidual_noskip = both "
        "(RGL-NoResidual-NoSkip)",
    )
    ap.add_argument(
        "--val-split",
        dest="val_split",
        action="store_true",
        help="control: carve the validation holdout out of the 80%% training portion (fit set = the rest) and log "
        "its loss; by default the whole training portion is the fit set",
    )
    ap.add_argument(
        "--noresidual-readout",
        dest="noresidual_readout",
        choices=NORESIDUAL_READOUTS,
        default="mean",
        help="--variant noresidual / noresidual_noskip only: network output = mean of the layer readouts (default) "
        "or the final layer's readout",
    )
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
