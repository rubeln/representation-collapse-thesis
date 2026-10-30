"""
Dataset loaders + the shared split/scaling protocol
===================================================
Same nine regression benchmarks (ten targets) as the other projects in this
repository, but every loader caches its parsed arrays as an ``.npz`` under
``data_cache/`` so that repeated train/predict runs do not re-download and
re-parse the UCI archives.  If a download fails the loaders fall back to a
synthetic linear problem of the same shape, exactly like the reference
implementation.

``split_and_scale()`` reproduces the evaluation protocol used by
``f_once_progressive_residual_regression/predict.py`` and
``regression_datasets/predict.py`` (80/20 split driven by a seed,
``StandardScaler`` on the features, mean/std standardisation of the target),
so the metrics produced here are directly comparable with those projects.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile

import numpy as np
from sklearn.preprocessing import StandardScaler

SEED = 42
SPLIT = 0.20

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, "data_cache")


# ── split / scaling protocol ────────────────────────────────────────────────

def split_and_scale(X: np.ndarray, y: np.ndarray, seed: int, split: float = SPLIT):
    """Seeded 80/20 split, feature standardisation, target standardisation.

    Returns ``(X_tr, y_tr_std, X_te, y_te_std, y_mean, y_std)``.
    """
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


# ── caching / fetching helpers ──────────────────────────────────────────────

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _cached(name: str):
    """Memorise a loader's ``(X, Y)`` return value in ``data_cache/<name>.npz``."""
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


# ── registry ────────────────────────────────────────────────────────────────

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
    """Yield ``(y_vector, output_name)`` pairs; multi-target sets give one per column."""
    Y = np.asarray(Y)
    if Y.ndim == 2 and Y.shape[1] > 1:
        return [(Y[:, i].astype(np.float64), name) for i, name in enumerate(onames)]
    return [(Y.ravel().astype(np.float64), onames[0])]
