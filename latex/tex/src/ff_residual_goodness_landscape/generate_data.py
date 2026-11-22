"""
generate_data.py - Forward-Forward regression data + negative sampling
======================================================================
Script #1 of 3 for the "residual goodness landscape" Forward-Forward
regressor (see model.py for the algorithm).  Loads each benchmark, applies
the same 80/20 split + standardisation recipe as the other projects in this
repository, carves a validation split out of the training portion, and
generates the *negative* targets that the goodness function is trained
against.

Negatives per training sample (all in standardised target units,
``sigma = std(y_train)``):

  1. ``y + d``  and  2. ``y - d``   with ``d ~ U(DELTA_LO, DELTA_HI) * sigma``
     Distance-aware, multi-scale: a per-sample random margin shapes how
     sharply the goodness peak around the true value has to fall off,
     instead of a single fixed delta.
  3. ``y_j``, the target of a *different* training sample (at least
     ``DELTA_LO * sigma`` away).
     This one matters: without it the cheapest way to satisfy "goodness high
     at y, low at y +/- d" is to ignore x and make goodness high near the
     marginal mean of y - a network that predicts the mean for everything.
     A shuffled target has the right marginal distribution but is wrong for
     *this* x, so the shortcut no longer wins.

``make_negatives()`` is re-used by train.py to build the negatives of the
deeper layers, whose targets are residuals rather than the raw y.

Output: ``data/<Dataset>_<Target>_ff.npz``

Usage:
    python3 generate_data.py
    python3 generate_data.py --datasets Diabetes,Airfoil
"""

from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile

import numpy as np
from sklearn.preprocessing import StandardScaler

SEED = 42
SPLIT = 0.20
VAL_FRACTION = 0.125     # of the training portion -> 10 % of the full dataset
DELTA_LO = 0.3           # negative margins, in units of the target's std
DELTA_HI = 2.0

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, "data_cache")
DATA_DIR = "data"


# ── split / scaling protocol (identical to the other projects) ──────────────

def split_and_scale(X: np.ndarray, y: np.ndarray, seed: int, split: float = SPLIT):
    """Seeded 80/20 split, feature standardisation, target standardisation."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * split)
    X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
    X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    ym = float(y_tr.mean())
    ys = float(y_tr.std() + 1e-8)
    return X_tr, (y_tr - ym) / ys, X_te, (y_te - ym) / ys, ym, ys


# ── negative sampling ───────────────────────────────────────────────────────

def make_negatives(r: np.ndarray, scale: float, rng: np.random.Generator,
                   delta_lo: float = DELTA_LO, delta_hi: float = DELTA_HI) -> np.ndarray:
    """Three negatives per sample: ``r + d``, ``r - d`` and a foreign target.

    ``r`` is the value the layer is supposed to recognise (the raw target for
    layer 0, the remaining residual for deeper layers) and ``scale`` its std.
    """
    n = len(r)
    d = rng.uniform(delta_lo, delta_hi, n) * scale
    foreign = r[rng.permutation(n)]
    too_close = np.abs(foreign - r) < delta_lo * scale
    for _ in range(5):                       # redraw foreign targets that are near-correct
        if not too_close.any():
            break
        foreign[too_close] = r[rng.permutation(n)][too_close]
        too_close = np.abs(foreign - r) < delta_lo * scale
    foreign[too_close] = r[too_close] + np.where(rng.random(n)[too_close] < 0.5, -1.0, 1.0) * d[too_close]
    return np.stack([r + d, r - d, foreign], axis=1)


# ── caching / fetching helpers ──────────────────────────────────────────────

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _cached(name: str):
    """Memoise a loader's ``(X, Y)`` return value in ``data_cache/<name>.npz``."""
    def decorator(fn):
        def wrapper():
            path = os.path.join(CACHE_DIR, f"{name}.npz")
            if os.path.exists(path):
                with np.load(path) as z:
                    print(f"  {name}: aus Cache geladen ({path})")
                    return z["X"], z["Y"]
            X, Y = fn()
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.savez_compressed(path, X=X, Y=Y)
            return X, Y
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper
    return decorator


def _synth(n: int, p: int, q: int = 1, noise: float = 0.3):
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((n, p))
    W = rng.standard_normal((p, q))
    Y = X @ W + rng.standard_normal((n, q)) * noise
    return X, Y.ravel() if q == 1 else Y


# ── loaders ─────────────────────────────────────────────────────────────────

@_cached("diabetes")
def load_diabetes():
    """10 Features | Ziel: Krankheitsverlauf (skaliert)"""
    try:
        from sklearn.datasets import load_diabetes as _ld
        d = _ld()
        print("  Diabetes: geladen via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  Diabetes: Fallback synthetisch ({e})")
        return _synth(442, 10)


@_cached("energy_efficiency")
def load_energy_efficiency():
    """8 Features | Ziele: Heating Load (Y1), Cooling Load (Y2)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00242/ENB2012_data.xlsx")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        print("  Energy Efficiency: geladen via UCI")
        return (df.iloc[:, :8].values.astype(np.float64),
                df.iloc[:, 8:10].values.astype(np.float64))
    except Exception as e:
        print(f"  Energy Efficiency: Fallback synthetisch ({e})")
        return _synth(768, 8, q=2)


@_cached("superconductivity")
def load_superconductivity():
    """81 Features | Ziel: Kritische Temperatur"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00464/superconduct.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            df = pd.read_csv(f)
        print("  Superconductivity: geladen via UCI")
        return (df.iloc[:, :-1].values.astype(np.float64),
                df.iloc[:, -1].values.astype(np.float64))
    except Exception as e:
        print(f"  Superconductivity: Fallback synthetisch ({e})")
        return _synth(5000, 81)


@_cached("california_housing")
def load_california_housing():
    """8 Features | Ziel: Medianhaeuserpreise (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        print("  California Housing: geladen via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  California Housing: Fallback synthetisch ({e})")
        return _synth(20640, 8)


@_cached("concrete")
def load_concrete():
    """8 Features | Ziel: Druckfestigkeit (MPa)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/concrete/compressive/Concrete_Data.xls")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        print("  Concrete: geladen via UCI")
        return (df.iloc[:, :8].values.astype(np.float64),
                df.iloc[:, 8].values.astype(np.float64))
    except Exception as e:
        print(f"  Concrete: Fallback synthetisch ({e})")
        return _synth(1030, 8)


@_cached("airfoil")
def load_airfoil():
    """5 Features | Ziel: Schalldruckpegel (dB)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00291/airfoil_self_noise.dat")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        print("  Airfoil: geladen via UCI")
        return (df.iloc[:, :5].values.astype(np.float64),
                df.iloc[:, 5].values.astype(np.float64))
    except Exception as e:
        print(f"  Airfoil: Fallback synthetisch ({e})")
        return _synth(1503, 5)


@_cached("wine_quality")
def load_wine_quality():
    """11 Features | Ziel: Weinqualitaet (0-10)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/wine-quality/winequality-red.csv")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        print("  Wine Quality: geladen via UCI")
        return (df.iloc[:, :11].values.astype(np.float64),
                df.iloc[:, 11].values.astype(np.float64))
    except Exception as e:
        print(f"  Wine Quality: Fallback synthetisch ({e})")
        return _synth(1599, 11)


@_cached("bike_sharing")
def load_bike_sharing():
    """12 Features | Ziel: Anzahl Fahrradverleihungen (cnt)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00275/Bike-Sharing-Dataset.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("hour.csv") as f:
            df = pd.read_csv(f)
        feats = ["season", "yr", "mnth", "hr", "holiday", "weekday",
                 "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
        print("  Bike Sharing: geladen via UCI")
        return (df[feats].values.astype(np.float64),
                df["cnt"].values.astype(np.float64))
    except Exception as e:
        print(f"  Bike Sharing: Fallback synthetisch ({e})")
        return _synth(17379, 12)


@_cached("auto_mpg")
def load_auto_mpg():
    """7 Features | Ziel: Kraftstoffverbrauch (mpg)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/auto-mpg/auto-mpg.data")
    try:
        import pandas as pd
        cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
                "acceleration", "model_year", "origin", "car_name"]
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=r"\s+",
                         names=cols, na_values="?")
        df = df.drop(columns=["car_name"]).dropna()
        feat_cols = ["cylinders", "displacement", "horsepower", "weight",
                     "acceleration", "model_year", "origin"]
        print("  Auto MPG: geladen via UCI")
        return (df[feat_cols].values.astype(np.float64),
                df["mpg"].values.astype(np.float64))
    except Exception as e:
        print(f"  Auto MPG: Fallback synthetisch ({e})")
        return _synth(392, 7)


DATASETS = [
    ("California_Housing", load_california_housing, ["MedHouseVal"]),
    ("Diabetes",           load_diabetes,           ["Progress"]),
    ("Energy_Efficiency",  load_energy_efficiency,  ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity",  load_superconductivity,  ["Critical_Temp"]),
    ("Concrete",           load_concrete,           ["Compressive_Strength"]),
    ("Airfoil",            load_airfoil,            ["Sound_Pressure"]),
    ("Wine_Quality",       load_wine_quality,       ["Quality"]),
    ("Bike_Sharing",       load_bike_sharing,       ["Count"]),
    ("Auto_MPG",           load_auto_mpg,           ["MPG"]),
]


def iter_outputs(Y: np.ndarray, onames):
    Y = np.asarray(Y)
    if Y.ndim == 2 and Y.shape[1] > 1:
        return [(Y[:, i].astype(np.float64), name) for i, name in enumerate(onames)]
    return [(Y.ravel().astype(np.float64), onames[0])]


# ── dataset generation ──────────────────────────────────────────────────────

def generate(X: np.ndarray, y: np.ndarray, dname: str, oname: str) -> str:
    X_tr, y_tr, X_te, y_te, ym, ys = split_and_scale(X, y, SEED)

    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    X_val, y_val = X_tr[order[:n_val]], y_tr[order[:n_val]]
    X_fit, y_fit = X_tr[order[n_val:]], y_tr[order[n_val:]]

    scale = float(y_fit.std() + 1e-8)
    y_neg = make_negatives(y_fit, scale, rng)

    os.makedirs(DATA_DIR, exist_ok=True)
    tag = f"{dname}_{oname.replace(' ', '_')}"
    path = os.path.join(DATA_DIR, f"{tag}_ff.npz")
    np.savez(path,
             X_train=X_fit, y_train_pos=y_fit, y_train_neg=y_neg,
             X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
             y_mean=ym, y_std=ys, target_scale=scale,
             delta_lo=DELTA_LO, delta_hi=DELTA_HI)
    print(f"  -> {tag}: fit={len(X_fit)} val={len(X_val)} test={len(X_te)}  "
          f"in_size={X_fit.shape[1]}  negatives/sample={y_neg.shape[1]}  "
          f"delta in [{DELTA_LO}, {DELTA_HI}] * {scale:.3f}")
    print(f"     saved: {path}")
    return path


def main(args) -> None:
    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - data + negative sampling")
    print(f"  negatives: y +/- U({DELTA_LO}, {DELTA_HI}) * std(y)  and one foreign target")
    print(f"  Ausgabe: {DATA_DIR}/")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Datensatz: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            generate(X, y, dname, oname)

    print(f"\n{'=' * 66}\n  Fertig. Daten in {DATA_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="generate_data",
                                 description="Build FF regression splits with negative targets.")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
