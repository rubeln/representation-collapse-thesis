"""
Forward-Once vs. Adam – Regression Benchmark (Datasets 3–13)
============================================================
 3. Diabetes            (sklearn)   10 features  1 output
 4. Energy Efficiency   (UCI)        8 features  2 outputs -> 2 separate networks
 5. Superconductivity   (UCI)       81 features  1 output
 6. Concrete            (UCI)        8 features  1 output
 7. Airfoil             (UCI)        5 features  1 output
 8. Wine Quality        (UCI)       11 features  1 output
 9. Bike Sharing        (UCI)       12 features  1 output
10. Auto MPG            (UCI)        7 features  1 output
11. Appliances Energy   (UCI)       27 features  1 output
12. Machine Tool Wear   (local CSV) 151 features  1 output
13. UJIIndoorLoc        (local CSV) 520 features  2 outputs -> 2 separate networks

Architecture (same for Forward-Once and Adam):
    input -> 64 -> 32 -> 16 -> 1  (ReLU hidden layers, linear output)

Forward-Once: exactly the same goodness learning rule as in forward_once_california.py
Adam:         standard backpropagation with the Adam optimizer (lr=1e-3), online (one sample per update)
Adam (B=32):  control ``adam_mb32`` ("Adam-Base-MB32"): the same network, loss (0.5 * squared error), learning rate,
              epochs and per-epoch shuffling as ``adam``, but one update per mini-batch of 32 samples (mean gradient).
              It tells whether the outlier seeds of the online ``adam`` (batch size 1) are a batch-size artifact.
              Not part of the default ``--modes``; train it with ``--modes adam_mb32``.

Plots:  results_plots/<dataset>_<output>_mse.png
        (Forward-Once train/test vs. Adam train/test over 200 episodes)

Dependencies:
    pip install numpy scikit-learn matplotlib pandas openpyxl xlrd

Local data: Machine Tool Wear reads ../legacy/prior_research/ff_playground/src/datasets_csv/machine_tool_wear.csv,
UJIIndoorLoc reads ../datasets/UJIIndoorLoc/trainingData.csv.
"""

import argparse
import functools
import io
import os
import pickle
import urllib.request
import zipfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from perf_tracker import PerfRun, count_flops, peak_bytes
from sklearn.preprocessing import StandardScaler

# ─── Seed & Hyperparameters ──────────────────────────────────────────────────

SEED = 42


def seed_list(n: int) -> list:
    """Seeds of a multi-seed run: FIRST, FIRST+1, ... (FIRST = SEED unless FF_FIRST_SEED is set, see run_all.py)."""
    first = int(os.environ.get("FF_FIRST_SEED", SEED))
    return [first + i for i in range(max(1, int(n)))]


def seed_suffix(seed: int) -> str:
    """File-name suffix of a seed: empty for the base seed so legacy names stay valid."""
    return "" if seed == SEED else f"_s{seed}"


HIDDEN = [64, 32, 16]  # Hidden layers (identical for FO & Adam)
MAX_EP = 200
SPLIT = 0.20

# Forward-Once
LR_FO = 0.8e-3
LR_OUT = 0.8e-2
GRAD_CLIP = 1.0

# Adam
ADAM_LR = 1e-3
B1, B2 = 0.9, 0.999
EPS_ADAM = 1e-8
ADAM_MB_BATCH = 32  # batch size of the ``adam_mb32`` control (everything else identical to ``adam``)

OUT_DIR = "results_plots"
MODELS_DIR = "trained_models"  # Directory to save the final-epoch models
PROJECT = "fo_basic"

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


VALID_MODES = ("forward_once", "adam_mb32")
MODES = ["forward_once", "adam_mb32"]  # default: the two main methods; ``adam_mb32`` is an opt-in control (--modes)
MODE_LABELS = {
    "forward_once": "Forward-Once",
    "adam": "Adam",
    "adam_mb32": f"Adam (B={ADAM_MB_BATCH})",
}


# ─── Helper functions ────────────────────────────────────────────────────────


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def bias_norm(h: np.ndarray) -> np.ndarray:
    """Appends a bias neuron (value 1) and applies L2 normalization."""
    return l2_norm(np.append(h, 1.0))


# ─── Forward-Once Regressor ─────────────────────────────────────────────────


class ForwardOnceRegressor:
    """
    Exactly the same learning rule as in the California Housing example,
    parameterized via in_size:

      Architecture:  in_size -> 64 -> 32 -> 16 -> 1  (linear output neuron)

      Each hidden layer l:
        Append bias neuron + L2-normalize -> goodness update proportional to the error e:
          W[l] -= lr_fo * e * 2 * outer(h_in_norm, h * relu'(z))

      Output neuron (linear, delta learning rule):
          y_pred  = w_out . h_last_norm + b_out
          w_out  -= lr_out * clip(e) * h_last_norm
          b_out  -= lr_out * clip(e)
    """

    def __init__(self, in_size: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.sizes = [in_size] + HIDDEN  # e.g. [10, 64, 32, 16]
        self.nh = len(self.sizes) - 1
        self.W: list = []
        for layer in range(self.nh):
            fi = self.sizes[layer] + 1  # +1 for built-in bias neuron
            fo = self.sizes[layer + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
        out_in = self.sizes[-1] + 1
        self.w_out = rng.standard_normal(out_in) * np.sqrt(2.0 / out_in)
        self.b_out = 0.0

    def _forward(self, x: np.ndarray):
        h_n = bias_norm(x)
        h_ins, acts, zs = [h_n.copy()], [], []
        for layer in range(self.nh):
            z = h_n @ self.W[layer]
            h = relu(z)
            zs.append(z)
            acts.append(h.copy())
            h_n = bias_norm(h)
            h_ins.append(h_n.copy())
        y_pred = float(np.dot(self.w_out, h_ins[-1]) + self.b_out)
        return y_pred, acts, zs, h_ins

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        y_pred, acts, zs, h_ins = self._forward(x)
        e = y_pred - float(y_true)
        for layer in range(self.nh):
            rmask = (zs[layer] > 0.0).astype(np.float64)
            d = e * 2.0 * acts[layer] * rmask
            dn = np.linalg.norm(d)
            if dn > GRAD_CLIP:
                d *= GRAD_CLIP / dn
            self.W[layer] -= LR_FO * np.outer(h_ins[layer], d)

        # Local head update
        ec = np.clip(e, -GRAD_CLIP, GRAD_CLIP)
        self.w_out -= LR_OUT * ec * h_ins[-1]
        self.b_out -= LR_OUT * ec


# ─── Adam Backprop Regressor ─────────────────────────────────────────────────


class AdamRegressor:
    """
    Standard backpropagation with the Adam optimizer.
    Same architecture as ForwardOnceRegressor:
      in_size -> 64 -> 32 -> 16 -> 1  (ReLU hidden layers, linear output)
    No L2 normalization, no bias-as-neuron – classic b vectors.
    Online training (1 sample per update), t counts across all steps.  ``train_batch`` / ``predict_batch`` add the
    mini-batch variant used by the ``adam_mb32`` control (same parameters, same Adam, same loss).
    """

    def __init__(self, in_size: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.sizes = [in_size] + HIDDEN + [1]  # e.g. [10, 64, 32, 16, 1]
        self.nl = len(self.sizes) - 1
        self.W, self.b = [], []
        for layer in range(self.nl):
            fi, fo = self.sizes[layer], self.sizes[layer + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            self.b.append(np.zeros(fo))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def _forward(self, x: np.ndarray):
        acts = [x.copy()]
        zs = []
        h = x.copy()
        for layer in range(self.nl):
            z = h @ self.W[layer] + self.b[layer]
            zs.append(z)
            h = relu(z) if layer < self.nl - 1 else z  # last layer: linear
            acts.append(h.copy())
        return float(acts[-1][0]), acts, zs

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        y_pred, acts, zs = self._forward(x)
        self.t += 1
        # dL/d_output = (y_pred - y_true)  for L = 0.5*(y_pred-y_true)^2
        delta = np.array([y_pred - float(y_true)])

        for layer in reversed(range(self.nl)):
            dW = np.outer(acts[layer], delta)  # gradient W[layer]
            db = delta.copy()  # gradient b[layer]
            if layer > 0:
                # Gradient towards the input: through the ReLU of the previous layer
                delta = delta @ self.W[layer].T
                delta *= (zs[layer - 1] > 0).astype(np.float64)  # ReLU'

            self._adam_update(layer, dW, db)

    def _adam_update(self, layer: int, dW: np.ndarray, db: np.ndarray):
        """One Adam step of layer ``layer`` (``self.t`` has already been incremented for this update)."""
        t = self.t
        # Adam moment estimates
        self.mW[layer] = B1 * self.mW[layer] + (1 - B1) * dW
        self.vW[layer] = B2 * self.vW[layer] + (1 - B2) * dW**2
        self.mb[layer] = B1 * self.mb[layer] + (1 - B1) * db
        self.vb[layer] = B2 * self.vb[layer] + (1 - B2) * db**2
        # Bias correction
        mWh = self.mW[layer] / (1.0 - B1**t)
        vWh = self.vW[layer] / (1.0 - B2**t)
        mbh = self.mb[layer] / (1.0 - B1**t)
        vbh = self.vb[layer] / (1.0 - B2**t)
        # Parameter update
        self.W[layer] -= ADAM_LR * mWh / (np.sqrt(vWh) + EPS_ADAM)
        self.b[layer] -= ADAM_LR * mbh / (np.sqrt(vbh) + EPS_ADAM)

    # ── mini-batch variant (``adam_mb32`` control) ──────────────────────────

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorised ``predict`` for a matrix of samples (same weights, same arithmetic per row)."""
        h = X
        for layer in range(self.nl):
            z = h @ self.W[layer] + self.b[layer]
            h = relu(z) if layer < self.nl - 1 else z
        return h[:, 0]

    def train_batch(self, X: np.ndarray, y_true: np.ndarray):
        """One Adam update on a mini-batch: loss = mean over the batch of 0.5*(y_pred-y)^2, i.e. the mean of the
        per-sample gradients of ``train_sample``.  With a batch of one row it is identical to ``train_sample``."""
        m = len(X)
        acts, zs = [X], []
        h = X
        for layer in range(self.nl):
            z = h @ self.W[layer] + self.b[layer]
            zs.append(z)
            h = relu(z) if layer < self.nl - 1 else z  # last layer: linear
            acts.append(h)
        self.t += 1
        delta = (h[:, 0] - np.asarray(y_true, dtype=np.float64))[:, None] / m  # (m, 1)

        for layer in reversed(range(self.nl)):
            dW = acts[layer].T @ delta  # (fan_in, fan_out): batch sum of the per-sample gradients / m
            db = delta.sum(axis=0)
            if layer > 0:
                delta = delta @ self.W[layer].T
                delta *= (zs[layer - 1] > 0).astype(np.float64)  # ReLU'
            self._adam_update(layer, dW, db)


# ─── Synthetic fallback ──────────────────────────────────────────────────

# ─── Dataset loaders ────────────────────────────────────────────────────────


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def load_diabetes():
    """10 features | Target: disease progression (scaled)"""
    try:
        from sklearn.datasets import load_diabetes as _ld

        d = _ld()
        print("  Diabetes: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(
            f"Diabetes: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_energy_efficiency():
    """8 features | Targets: Heating Load (Y1), Cooling Load (Y2)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    try:
        import pandas as pd

        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        X = df.iloc[:, :8].values.astype(np.float64)
        Y = df.iloc[:, 8:10].values.astype(np.float64)
        print("  Energy Efficiency: loaded via UCI")
        return X, Y
    except Exception as e:
        raise RuntimeError(
            f"Energy Efficiency: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_superconductivity():
    """81 features | Target: critical temperature"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00464/superconduct.zip"
    try:
        import pandas as pd

        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            df = pd.read_csv(f)
        X = df.iloc[:, :-1].values.astype(np.float64)
        y = df.iloc[:, -1].values.astype(np.float64)
        print("  Superconductivity: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Superconductivity: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_california_housing():
    """8 features | Target: median house prices (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing

        d = fetch_california_housing()
        print("  California Housing: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(
            f"California Housing: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_concrete():
    """8 features | Target: compressive strength (MPa)"""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/concrete/compressive/Concrete_Data.xls"
    )
    try:
        import pandas as pd

        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        X = df.iloc[:, :8].values.astype(np.float64)
        y = df.iloc[:, 8].values.astype(np.float64)
        print("  Concrete: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Concrete: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_airfoil():
    """5 features | Target: sound pressure level (dB)"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat"
    try:
        import pandas as pd

        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        X = df.iloc[:, :5].values.astype(np.float64)
        y = df.iloc[:, 5].values.astype(np.float64)
        print("  Airfoil: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Airfoil: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_wine_quality():
    """11 features | Target: wine quality (0–10)"""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    )
    try:
        import pandas as pd

        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        X = df.iloc[:, :11].values.astype(np.float64)
        y = df.iloc[:, 11].values.astype(np.float64)
        print("  Wine Quality: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Wine Quality: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_bike_sharing():
    """12 features | Target: number of bike rentals (cnt)"""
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
        X = df[feats].values.astype(np.float64)
        y = df["cnt"].values.astype(np.float64)
        print("  Bike Sharing: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Bike Sharing: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_auto_mpg():
    """7 features | Target: fuel consumption (mpg)"""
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
        X = df[feat_cols].values.astype(np.float64)
        y = df["mpg"].values.astype(np.float64)
        print("  Auto MPG: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(
            f"Auto MPG: download or parse failed, refusing a synthetic fallback ({e})"
        ) from e


def load_appliances_energy():
    """27 features | Target: appliance energy use (Wh)"""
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


def load_machine_tool_wear():
    """151 features | Target: tool flank wear Vb (mm)
    Two columns (CV3.X_SK, CV3.X_KURT) are missing in 571 of 2054 rows and are dropped."""
    import pandas as pd

    df = pd.read_csv(MACHINE_TOOL_WEAR_CSV)
    y = df["Vb"].values.astype(np.float64)
    X = df.drop(columns=["Vb"]).dropna(axis=1).values.astype(np.float64)
    print("  Machine Tool Wear: loaded from local CSV")
    return X, y


def load_uji_indoor_loc():
    """520 features | Targets: LONGITUDE, LATITUDE (UTM metres) -> 2 separate networks
    WAP RSSI features: 100 = access point not detected, replaced by -105 (below the weakest -104 dBm)."""
    import pandas as pd

    df = pd.read_csv(UJI_INDOOR_LOC_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    Y = df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)
    print("  UJIIndoorLoc: loaded from local CSV")
    return X, Y


# ─── Performance tracking (FLOPs & memory) ─────────────────────────────────


def _probe(model, x: np.ndarray, y: float) -> dict:
    """Measures FLOPs/peak memory per update (1 sample) and per inference (1 sample) on copies."""
    step = lambda m, a, b: m.train_sample(a, b)  # noqa: E731
    infer = lambda m, a: m.predict(a)  # noqa: E731
    return {
        "step": count_flops(step, model, x, y),
        "infer": count_flops(infer, model, x),
        "peak": {
            "train_step": peak_bytes(step, model, x, y),
            "inference": peak_bytes(infer, model, x),
        },
    }


def _probe_batch(model, X_b: np.ndarray, y_b: np.ndarray, x1: np.ndarray, X_rem=None, y_rem=None) -> dict:
    """Like ``_probe`` for the mini-batch Adam control: FLOPs/peak memory of one update on a full batch (and, if the
    epoch ends with a smaller batch, on that remainder) and of one single-sample inference, all on copies."""
    step = lambda m, a, b: m.train_batch(a, b)  # noqa: E731
    infer = lambda m, a: m.predict(a)  # noqa: E731
    out = {
        "step": count_flops(step, model, X_b, y_b),
        "infer": count_flops(infer, model, x1),
        "peak": {
            "train_step": peak_bytes(step, model, X_b, y_b),
            "inference": peak_bytes(infer, model, x1),
        },
    }
    if X_rem is not None and len(X_rem):
        out["step_rem"] = count_flops(step, model, X_rem, y_rem)
    return out


# ─── Training & Plotting ─────────────────────────────────────────────────────


def run_experiment(
    X: np.ndarray, y: np.ndarray, dname: str, oname: str, modes=MODES, seed: int = SEED
):
    """
    Trains the models selected in `modes` ("forward_once", "adam", "adam_mb32" or any combination)
    for MAX_EP episodes each on one dataset and saves a comparison PNG plot.
    """
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")
    rng = np.random.default_rng(seed)
    test = uji_test(dname, oname)
    if test is None:  # seeded 80/20 split of the whole dataset
        idx = rng.permutation(len(X))
        n_test = int(len(X) * SPLIT)
        X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
        X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]
    else:  # UJIIndoorLoc: trainingData.csv trains, validationData.csv tests
        X_tr, y_tr = X, y
        X_te, y_te = test

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    if test is None:  # target standardised with the training mean / std
        ym = y_tr.mean()
        ys = y_tr.std() + 1e-8
    else:  # target min-max scaled to [0, 1] with the training minimum and range
        ym = y_tr.min()
        ys = y_tr.max() - y_tr.min() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys

    in_sz = X_tr.shape[1]
    tag = f"{dname}/{oname}"
    arch = f"{in_sz}→" + "→".join(str(h) for h in HIDDEN) + "→1"

    print(f"\n  Architecture: {arch}  |  n_train={len(X_tr)}  n_test={len(X_te)}")

    fo_tr_hist, fo_te_hist = [], []
    ad_tr_hist, ad_te_hist = [], []
    mb_tr_hist, mb_te_hist = [], []
    # ── Forward-Once ──────────────────────────────────────────────────────
    if "forward_once" in modes:
        fo = ForwardOnceRegressor(in_sz, seed)
        rng_fo = np.random.default_rng(seed + 1)

        print(f"\n  [Forward-Once] {tag}")
        perf_fo = PerfRun(
            PROJECT, dname, oname, "forward_once", arch, data=(X_tr, y_trs, X_te, y_tes)
        )
        probe_fo = _probe(fo, X_tr[0], y_trs[0])
        for ep in range(1, MAX_EP + 1):
            perm = rng_fo.permutation(len(X_tr))
            for i in perm:
                fo.train_sample(X_tr[i], y_trs[i])
            pt = np.array([fo.predict(x) for x in X_tr])
            pv = np.array([fo.predict(x) for x in X_te])
            perf_fo.add("train", probe_fo["step"], len(X_tr))
            perf_fo.add("eval", probe_fo["infer"], len(X_tr) + len(X_te))
            perf_fo.end_epoch(ep)
            fo_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            fo_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ep == 1 or ep % 50 == 0:
                print(
                    f"    ep {ep:>3d}/{MAX_EP}  |  Train={fo_tr_hist[-1]:.4f}"
                    f"  Test={fo_te_hist[-1]:.4f}"
                )
        print(f"  -> Forward-Once final epoch {MAX_EP}/{MAX_EP}  (Test MSE={fo_te_hist[-1]:.4f})")
        if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
            perf_fo.finish(
                fo,
                inference=probe_fo["infer"],
                peak=probe_fo["peak"],
                extra={
                    "epochs_run": MAX_EP,
                    "n_updates": MAX_EP * len(X_tr),
                    "update_steps": MAX_EP * len(X_tr),
                    "batch_size": 1,
                },
            )

    # ── Adam ──────────────────────────────────────────────────────────────
    if "adam" in modes:
        ad = AdamRegressor(in_sz, seed)
        rng_ad = np.random.default_rng(seed + 1)  # same order as FO

        print(f"\n  [Adam] {tag}")
        perf_ad = PerfRun(PROJECT, dname, oname, "adam", arch, data=(X_tr, y_trs, X_te, y_tes))
        probe_ad = _probe(ad, X_tr[0], y_trs[0])
        for ep in range(1, MAX_EP + 1):
            perm = rng_ad.permutation(len(X_tr))
            for i in perm:
                ad.train_sample(X_tr[i], y_trs[i])
            pt = np.array([ad.predict(x) for x in X_tr])
            pv = np.array([ad.predict(x) for x in X_te])
            perf_ad.add("train", probe_ad["step"], len(X_tr))
            perf_ad.add("eval", probe_ad["infer"], len(X_tr) + len(X_te))
            perf_ad.end_epoch(ep)
            ad_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            ad_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ep == 1 or ep % 50 == 0:
                print(
                    f"    ep {ep:>3d}/{MAX_EP}  |  Train={ad_tr_hist[-1]:.4f}"
                    f"  Test={ad_te_hist[-1]:.4f}"
                )
        print(f"  -> Adam final epoch {MAX_EP}/{MAX_EP}  (Test MSE={ad_te_hist[-1]:.4f})")
        if seed == SEED:
            perf_ad.finish(
                ad,
                inference=probe_ad["infer"],
                peak=probe_ad["peak"],
                extra={
                    "epochs_run": MAX_EP,
                    "n_updates": MAX_EP * len(X_tr),
                    "update_steps": MAX_EP * len(X_tr),
                    "batch_size": 1,
                },
            )

    # ── Adam, mini-batch control (B = ADAM_MB_BATCH) ──────────────────────
    # Same network / initialisation / loss / lr / epochs / per-epoch permutation as the online Adam above; the only
    # change is one update per mini-batch (mean gradient) instead of one per sample.  Every sample is used in every
    # epoch: the last batch of an epoch is smaller if n_train is not a multiple of the batch size.
    if "adam_mb32" in modes:
        mb = AdamRegressor(in_sz, seed)
        rng_mb = np.random.default_rng(seed + 1)  # same permutations as the online Adam
        n_tr, bsz = len(X_tr), ADAM_MB_BATCH
        n_full, rem = divmod(n_tr, bsz)
        steps_per_epoch = n_full + (1 if rem else 0)

        print(f"\n  [Adam B={bsz}] {tag}  ({steps_per_epoch} updates / epoch)")
        perf_mb = PerfRun(
            PROJECT, dname, oname, "adam_mb32", arch, data=(X_tr, y_trs, X_te, y_tes)
        )
        probe_mb = _probe_batch(
            mb, X_tr[:bsz], y_trs[:bsz], X_tr[0], X_tr[n_full * bsz :], y_trs[n_full * bsz :]
        )
        for ep in range(1, MAX_EP + 1):
            perm = rng_mb.permutation(n_tr)
            for start in range(0, n_tr, bsz):
                idx = perm[start : start + bsz]
                mb.train_batch(X_tr[idx], y_trs[idx])
            pt = mb.predict_batch(X_tr)  # same arithmetic as predict(), vectorised
            pv = mb.predict_batch(X_te)
            perf_mb.add("train", probe_mb["step"], n_full)
            if rem:
                perf_mb.add("train", probe_mb["step_rem"], 1)
            perf_mb.add("eval", probe_mb["infer"], len(X_tr) + len(X_te))
            perf_mb.end_epoch(ep)
            mb_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            mb_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ep == 1 or ep % 50 == 0:
                print(
                    f"    ep {ep:>3d}/{MAX_EP}  |  Train={mb_tr_hist[-1]:.4f}"
                    f"  Test={mb_te_hist[-1]:.4f}"
                )
        print(f"  -> Adam B={bsz} final epoch {MAX_EP}/{MAX_EP}  (Test MSE={mb_te_hist[-1]:.4f})")
        if seed == SEED:
            perf_mb.finish(
                mb,
                inference=probe_mb["infer"],
                peak=probe_mb["peak"],
                extra={
                    "epochs_run": MAX_EP,
                    "n_updates": MAX_EP * steps_per_epoch,
                    "update_steps": MAX_EP * steps_per_epoch,
                    "batch_size": bsz,
                },
            )

    # ── Plot (only the trained mode(s)) ───────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    eps = list(range(1, MAX_EP + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    title = " vs. ".join(MODE_LABELS[m] for m in modes)
    fig.suptitle(f"{title}  –  {dname}  ({oname})", fontsize=13, fontweight="bold")

    info_lines = []
    if "forward_once" in modes:
        ax.plot(eps, fo_tr_hist, color="#3a86ff", lw=1.8, label="Forward-Once  Train")
        ax.plot(eps, fo_te_hist, color="#3a86ff", lw=1.8, ls="--", label="Forward-Once  Test")
        info_lines.append(f"FO   final  Train={fo_tr_hist[-1]:.4f}  Test={fo_te_hist[-1]:.4f}")
    if "adam" in modes:
        ax.plot(eps, ad_tr_hist, color="#ff6b6b", lw=1.8, label="Adam  Train")
        ax.plot(eps, ad_te_hist, color="#ff6b6b", lw=1.8, ls="--", label="Adam  Test")
        info_lines.append(f"Adam final  Train={ad_tr_hist[-1]:.4f}  Test={ad_te_hist[-1]:.4f}")
    if "adam_mb32" in modes:
        ax.plot(eps, mb_tr_hist, color="#06d6a0", lw=1.8, label=f"Adam B={ADAM_MB_BATCH}  Train")
        ax.plot(
            eps, mb_te_hist, color="#06d6a0", lw=1.8, ls="--", label=f"Adam B={ADAM_MB_BATCH}  Test"
        )
        info_lines.append(
            f"Adam B={ADAM_MB_BATCH} final  Train={mb_tr_hist[-1]:.4f}  Test={mb_te_hist[-1]:.4f}"
        )
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("MSE  (standardized targets)", fontsize=11)
    ax.set_title(f"MSE over {MAX_EP} episodes  |  Architecture: {arch}", fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.text(
        0.02,
        0.97,
        "\n".join(info_lines),
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "gray", "alpha": 0.9},
    )

    plt.tight_layout()
    safe_oname = oname.replace(" ", "_")
    # a run with the mini-batch control alone must not overwrite the plot of the two main methods
    plot_tag = "_adam_mb32" if set(modes) == {"adam_mb32"} else ""
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_mse{plot_tag}{seed_suffix(seed)}.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"\n  -> Plot saved: {fname}")

    # ── Save the final-epoch checkpoints for the trained mode(s) ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    if "forward_once" in modes:
        fo_path = os.path.join(
            MODELS_DIR, f"{dname}_{safe_oname}_forward_once{seed_suffix(seed)}.pkl"
        )
        with open(fo_path, "wb") as f:
            pickle.dump(fo, f)
        print(f"  -> Forward-Once model saved: {fo_path}")

    if "adam" in modes:
        ad_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_adam{seed_suffix(seed)}.pkl")
        with open(ad_path, "wb") as f:
            pickle.dump(ad, f)
        print(f"  -> Adam model saved: {ad_path}")

    if "adam_mb32" in modes:
        mb_path = os.path.join(
            MODELS_DIR, f"{dname}_{safe_oname}_adam_mb32{seed_suffix(seed)}.pkl"
        )
        with open(mb_path, "wb") as f:
            pickle.dump(mb, f)
        print(f"  -> Adam B={ADAM_MB_BATCH} model saved: {mb_path}")


# ─── Main program ───────────────────────────────────────────────────────────


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",")]
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")

    # (dataset name, loader function, [output labels])
    # For multi-dimensional outputs: one separate experiment per label
    DATASETS = [
        ("Diabetes", load_diabetes, ["Progress"]),
        ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
        ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
        ("Concrete", load_concrete, ["Compressive_Strength"]),
        ("Airfoil", load_airfoil, ["Sound_Pressure"]),
        ("Wine_Quality", load_wine_quality, ["Quality"]),
        ("Bike_Sharing", load_bike_sharing, ["Count"]),
        ("Auto_MPG", load_auto_mpg, ["MPG"]),
        ("California_Housing", load_california_housing, ["MedHouseVal"]),
        ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
        ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
    ]
    # UJIIndoorLoc is not part of the default run (as before) but can be selected with --datasets UJIIndoorLoc
    OPT_IN_DATASETS = [("UJIIndoorLoc", load_uji_indoor_loc, ["Longitude", "Latitude"])]
    if args.datasets:
        wanted = {d.strip() for d in args.datasets.split(",")}
        pool = DATASETS + OPT_IN_DATASETS
        unknown_ds = wanted - {name for name, _, _ in pool}
        if unknown_ds:
            raise ValueError(f"unknown dataset(s) {sorted(unknown_ds)}; choices: {[n for n, _, _ in pool]}")
        DATASETS = [d for d in pool if d[0] in wanted]

    print("=" * 62)
    print("  Forward-Once vs. Adam – Regression Benchmark")
    print(f"  Architecture: input -> {' -> '.join(str(h) for h in HIDDEN)} -> 1")
    print(f"  Episodes    : {MAX_EP}   |   Test fraction : {SPLIT * 100:.0f} %")
    print(f"  Modes       : {modes}")
    if "forward_once" in modes:
        print(f"  FO  lr_fo={LR_FO}  lr_out={LR_OUT}")
    if "adam" in modes:
        print(f"  Adam lr={ADAM_LR}  b1={B1}  b2={B2}  (online, batch 1)")
    if "adam_mb32" in modes:
        print(f"  Adam lr={ADAM_LR}  b1={B1}  b2={B2}  (mini-batch control, batch {ADAM_MB_BATCH})")
    print(f"  Output      : {OUT_DIR}/")
    print("=" * 62)

    for dname, loader, onames in DATASETS:
        print(f"\n{'=' * 62}")
        print(f"  Dataset: {dname}  (outputs: {onames})")
        print(f"{'=' * 62}")
        X, Y = loader()
        # Multi-dimensional output: one network per output
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            for oi, oname in enumerate(onames):
                for seed in seed_list(args.seeds):
                    print(f"\n  --- seed {seed} ({args.seeds} seed(s) in total) ---")
                    run_experiment(X, Y[:, oi], dname, oname, modes=modes, seed=seed)
        else:
            for seed in seed_list(args.seeds):
                print(f"\n  --- seed {seed} ({args.seeds} seed(s) in total) ---")
                run_experiment(X, Y, dname, onames[0], modes=modes, seed=seed)

    print(f"\n{'=' * 62}")
    print("  All experiments completed.")
    print(f"  Plots saved in: {OUT_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_once_regression_multiple",
        description="Train Forward-Once and/or Adam regressors per dataset.",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
        "its own split (default: 5 = seeds 42..46)",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset names (default: all except UJIIndoorLoc, "
        "which has to be asked for explicitly)",
    )
    ap.add_argument(
        "--modes",
        type=str,
        default=",".join(MODES),
        help=f"comma-separated modes to train: {', '.join(VALID_MODES)} "
        f"(default: {','.join(MODES)})",
    )
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
