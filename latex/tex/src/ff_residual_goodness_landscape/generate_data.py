"""
generate_data.py - Forward-Forward regression data
==================================================
Script #1 of 3 for the "residual goodness landscape" Forward-Forward
regressor (see model.py for the algorithm).  Loads each benchmark, applies
the same 80/20 split + standardisation recipe as the other projects in this
repository and carves a validation split out of the training portion.

No negative targets are sampled here: each layer contrasts the true residual
(positive) against *every* other candidate value on its own grid (negatives)
for the same input, see ``model.py``.  That covers near-misses as well as
far-away / foreign-target values without a hand-tuned margin, and the grid of
every deeper layer adapts to the residual it has to model.

Output: ``data/<Dataset>_<Target>_ff.npz``

Usage:
    python3 generate_data.py
    python3 generate_data.py --datasets Diabetes,Airfoil
"""

from __future__ import annotations

import argparse
import functools
import io
import os
import urllib.request
import zipfile

import numpy as np
from sklearn.preprocessing import StandardScaler

SEED = 42
SPLIT = 0.20
VAL_FRACTION = 0.125  # of the training portion -> 10 % of the full dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, "data_cache")
DATA_DIR = "data"


def seed_list(n: int) -> list:
    """Seeds of a multi-seed run: FIRST, FIRST+1, ... (FIRST = SEED unless FF_FIRST_SEED is set, see run_all.py)."""
    first = int(os.environ.get("FF_FIRST_SEED", SEED))
    return [first + i for i in range(max(1, int(n)))]


def seed_suffix(seed: int) -> str:
    """File-name suffix of a seed: empty for the base seed so legacy names stay valid."""
    return "" if seed == SEED else f"_s{seed}"


# ── split / scaling protocol (identical to the other projects) ──────────────


def split_and_scale(X: np.ndarray, y: np.ndarray, seed: int, split: float = SPLIT, test=None):
    """Feature standardisation and target scaling.

    Default: seeded 80/20 split of ``(X, y)``, target standardised with the training mean / std.
    With ``test=(X_te, y_te)`` (UJIIndoorLoc): ``(X, y)`` is the training file as it is and the test set is given;
    the target is min-max scaled to [0, 1] with the training minimum and range (ym = min, ys = max - min), so
    ``pred * ys + ym`` still maps back to the original units.
    """
    if test is None:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        n_test = int(len(X) * split)
        X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
        X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]
    else:
        X_tr, y_tr = X, y
        X_te, y_te = test

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    if test is None:
        ym = float(y_tr.mean())
        ys = float(y_tr.std() + 1e-8)
    else:
        ym = float(y_tr.min())
        ys = float(y_tr.max() - y_tr.min() + 1e-8)
    return X_tr, (y_tr - ym) / ys, X_te, (y_te - ym) / ys, ym, ys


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
                    print(f"  {name}: loaded from cache ({path})")
                    return z["X"], z["Y"]
            X, Y = fn()
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.savez_compressed(path, X=X, Y=Y)
            return X, Y

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return decorator


# ── loaders ─────────────────────────────────────────────────────────────────

# Local datasets, resolved relative to this project folder (not the working directory)
_HERE = os.path.dirname(os.path.abspath(__file__))
MACHINE_TOOL_WEAR_CSV = os.path.join(
    _HERE,
    "..",
    "legacy",
    "prior_research",
    "ff_playground",
    "src",
    "datasets_csv",
    "machine_tool_wear.csv",
)
UJI_INDOOR_LOC_CSV = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "trainingData.csv")
UJI_TEST_CSV = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "validationData.csv")
UJI_NAME = "UJIIndoorLoc"


@functools.cache
def _uji_test_arrays():
    """validationData.csv: the held-out UJI test set (same columns as trainingData.csv)."""
    import pandas as pd

    df = pd.read_csv(UJI_TEST_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    return X, df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)


def uji_test(dname: str, oname: str):
    """Fixed test set ``(X_te, y_te)`` of one UJI output, or None for the seeded 80/20 protocol."""
    if dname != UJI_NAME:
        return None
    X, Y = _uji_test_arrays()
    return X, Y[:, ["Longitude", "Latitude"].index(oname)]


@_cached("diabetes")
def load_diabetes():
    """10 features | target: disease progression (scaled)"""
    try:
        from sklearn.datasets import load_diabetes as _ld

        d = _ld()
        print("  Diabetes: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(
            f"Diabetes: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("energy_efficiency")
def load_energy_efficiency():
    """8 features | targets: Heating Load (Y1), Cooling Load (Y2)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    try:
        import pandas as pd

        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        print("  Energy Efficiency: loaded via UCI")
        return (
            df.iloc[:, :8].values.astype(np.float64),
            df.iloc[:, 8:10].values.astype(np.float64),
        )
    except Exception as e:
        raise RuntimeError(
            f"Energy Efficiency: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("superconductivity")
def load_superconductivity():
    """81 features | target: critical temperature"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00464/superconduct.zip"
    try:
        import pandas as pd

        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            df = pd.read_csv(f)
        print("  Superconductivity: loaded via UCI")
        return (df.iloc[:, :-1].values.astype(np.float64), df.iloc[:, -1].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Superconductivity: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("california_housing")
def load_california_housing():
    """8 features | target: median house price (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing

        d = fetch_california_housing()
        print("  California Housing: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(
            f"California Housing: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("concrete")
def load_concrete():
    """8 features | target: compressive strength (MPa)"""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/concrete/compressive/Concrete_Data.xls"
    )
    try:
        import pandas as pd

        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        print("  Concrete: loaded via UCI")
        return (df.iloc[:, :8].values.astype(np.float64), df.iloc[:, 8].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Concrete: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("airfoil")
def load_airfoil():
    """5 features | target: sound pressure level (dB)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat"
    try:
        import pandas as pd

        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        print("  Airfoil: loaded via UCI")
        return (df.iloc[:, :5].values.astype(np.float64), df.iloc[:, 5].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Airfoil: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("wine_quality")
def load_wine_quality():
    """11 features | target: wine quality (0-10)"""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    )
    try:
        import pandas as pd

        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        print("  Wine Quality: loaded via UCI")
        return (df.iloc[:, :11].values.astype(np.float64), df.iloc[:, 11].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Wine Quality: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("bike_sharing")
def load_bike_sharing():
    """12 features | target: number of bike rentals (cnt)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip"
    try:
        import pandas as pd

        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("hour.csv") as f:
            df = pd.read_csv(f)
        feats = [
            "season",
            "yr",
            "mnth",
            "hr",
            "holiday",
            "weekday",
            "workingday",
            "weathersit",
            "temp",
            "atemp",
            "hum",
            "windspeed",
        ]
        print("  Bike Sharing: loaded via UCI")
        return (df[feats].values.astype(np.float64), df["cnt"].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Bike Sharing: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("auto_mpg")
def load_auto_mpg():
    """7 features | target: fuel consumption (mpg)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
    try:
        import pandas as pd

        cols = [
            "mpg",
            "cylinders",
            "displacement",
            "horsepower",
            "weight",
            "acceleration",
            "model_year",
            "origin",
            "car_name",
        ]
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=r"\s+", names=cols, na_values="?")
        df = df.drop(columns=["car_name"]).dropna()
        feat_cols = [
            "cylinders",
            "displacement",
            "horsepower",
            "weight",
            "acceleration",
            "model_year",
            "origin",
        ]
        print("  Auto MPG: loaded via UCI")
        return (df[feat_cols].values.astype(np.float64), df["mpg"].values.astype(np.float64))
    except Exception as e:
        raise RuntimeError(
            f"Auto MPG: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("appliances_energy")
def load_appliances_energy():
    """27 features | target: appliance energy use (Wh)"""
    url = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
    try:
        import pandas as pd

        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("energydata_complete.csv") as f:
            df = pd.read_csv(f)
        y = df["Appliances"].values.astype(np.float64)
        X = df.drop(columns=["date", "Appliances"]).values.astype(np.float64)
        print("  Appliances Energy: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Appliances Energy: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


@_cached("machine_tool_wear")
def load_machine_tool_wear():
    """151 features | target: tool flank wear Vb (mm)
    Two columns (CV3.X_SK, CV3.X_KURT) are missing in 571 of 2054 rows and are dropped."""
    import pandas as pd

    df = pd.read_csv(MACHINE_TOOL_WEAR_CSV)
    y = df["Vb"].values.astype(np.float64)
    X = df.drop(columns=["Vb"]).dropna(axis=1).values.astype(np.float64)
    print("  Machine Tool Wear: loaded from local CSV")
    return X, y


@_cached("uji_indoor_loc")
def load_uji_indoor_loc():
    """520 features | targets: LONGITUDE, LATITUDE (UTM metres) -> 2 separate networks
    WAP RSSI features: 100 = access point not detected, replaced by -105 (below the weakest -104 dBm)."""
    import pandas as pd

    df = pd.read_csv(UJI_INDOOR_LOC_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    Y = df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)
    print("  UJIIndoorLoc: loaded from local CSV")
    return X, Y


DATASETS = [
    ("California_Housing", load_california_housing, ["MedHouseVal"]),
    ("Diabetes", load_diabetes, ["Progress"]),
    ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    ("Concrete", load_concrete, ["Compressive_Strength"]),
    ("Airfoil", load_airfoil, ["Sound_Pressure"]),
    ("Wine_Quality", load_wine_quality, ["Quality"]),
    ("Bike_Sharing", load_bike_sharing, ["Count"]),
    ("Auto_MPG", load_auto_mpg, ["MPG"]),
    ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
    ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
    ("UJIIndoorLoc", load_uji_indoor_loc, ["Longitude", "Latitude"]),
]


def iter_outputs(Y: np.ndarray, onames):
    Y = np.asarray(Y)
    if Y.ndim == 2 and Y.shape[1] > 1:
        return [(Y[:, i].astype(np.float64), name) for i, name in enumerate(onames)]
    return [(Y.ravel().astype(np.float64), onames[0])]


# ── dataset generation ──────────────────────────────────────────────────────


def generate(X: np.ndarray, y: np.ndarray, dname: str, oname: str, seed: int = SEED) -> str:
    X_tr, y_tr, X_te, y_te, ym, ys = split_and_scale(X, y, seed, test=uji_test(dname, oname))

    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    X_val, y_val = X_tr[order[:n_val]], y_tr[order[:n_val]]
    X_fit, y_fit = X_tr[order[n_val:]], y_tr[order[n_val:]]

    os.makedirs(DATA_DIR, exist_ok=True)
    tag = f"{dname}_{oname.replace(' ', '_')}"
    path = os.path.join(DATA_DIR, f"{tag}_ff{seed_suffix(seed)}.npz")
    np.savez(
        path,
        X_train=X_fit,
        y_train_pos=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        y_mean=ym,
        y_std=ys,
    )
    print(
        f"  -> {tag} (seed {seed}): fit={len(X_fit)} val={len(X_val)} test={len(X_te)}  "
        f"in_size={X_fit.shape[1]}"
    )
    print(f"     saved: {path}")
    return path


def main(args) -> None:
    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - data splits")
    print(f"  Output: {DATA_DIR}/")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Dataset: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            for seed in seed_list(args.seeds):
                generate(X, y, dname, oname, seed)

    print(f"\n{'=' * 66}\n  Done. Data in {DATA_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(
        prog="generate_data", description="Build FF regression train/val/test splits."
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset names (default: all)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="number of seeds (SEED, SEED+1, ...); each gets its own split "
        "(default: 1 = only the base seed)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
