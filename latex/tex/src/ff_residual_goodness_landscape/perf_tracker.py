"""
perf_tracker.py - FLOP and memory-footprint tracking for the NumPy models
=========================================================================
This file is deliberately self-contained and identical in every project that
uses it (``fo_basic``, ``fo_local_residual_cascade``,
``ff_residual_goodness_landscape``).  Everything is written to ``performance/``
relative to the directory the training script is started from.

FLOPs (measured, not estimated from a formula)
----------------------------------------------
``count_flops(fn, *args)`` runs ``fn`` once on *deep copies* of its arguments
whose arrays are wrapped in ``CountedArray``, an ``ndarray`` subclass that
intercepts every ufunc / ``dot`` / ``matmul`` call and tallies:

* matmul FLOPs      2 * k per output element of ``@`` / ``np.dot`` / ``.dot``;
                    ``np.linalg.solve`` counts 2/3 n^3 + 2 n^2 per right-hand side
* elementwise FLOPs 1 per output element of every other arithmetic ufunc
                    (add, mul, exp, sqrt, maximum, ...; comparisons, logical
                    ops and ``np.where`` selection are free); a reduction over
                    ``n`` values costs ``n - 1``.

Because the probe works on copies, the real model/optimiser state is never
touched.  Probing a whole training run would be far too slow, so the training
scripts probe one representative unit (one update step, one inference call)
and multiply by how often it really ran.  Not counted: random number
generation, indexing/copying, Python overhead, and arithmetic on arrays that
were created from scratch with ``np.empty``/``np.zeros`` and never mixed with
tracked data.

Memory
------
* ``state_bytes``       parameters / optimiser state / other buffers of a model
* ``peak_bytes``        peak *additional* heap used by one call (``tracemalloc``
                        sees NumPy allocations) - i.e. the activation/working set
* ``process_memory``    current and lifetime-peak resident set size of the process
"""

from __future__ import annotations

import copy
import csv
import json
import os
import pickle
import resource
import time
import tracemalloc
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

PERF_DIR = "performance"

PARAM_NAMES = {
    "W",
    "b",
    "v",
    "c",
    "w_out",
    "b_out",
    "wh",
    "bh",
    "w_out_list",
    "b_out_list",
    "w_readout",
    "w_readout_list",
}
OPTIMIZER_NAMES = {"opt", "opt_W", "opt_b", "opt_m", "opt_v", "mW", "vW", "mb", "vb"}

KNOWN_DATASETS = (
    "California_Housing",
    "Diabetes",
    "Energy_Efficiency",
    "Superconductivity",
    "Concrete",
    "Airfoil",
    "Wine_Quality",
    "Bike_Sharing",
    "Auto_MPG",
    "Appliances_Energy",
    "Machine_Tool_Wear",
    "UJIIndoorLoc",
)

# ufuncs that do no arithmetic
_FREE_UFUNCS = {
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "equal",
    "not_equal",
    "logical_and",
    "logical_or",
    "logical_xor",
    "logical_not",
    "isnan",
    "isinf",
    "isfinite",
    "signbit",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "invert",
    "left_shift",
    "right_shift",
}

_STATE = {"on": False, "matmul": 0, "elementwise": 0}


# ── FLOP counting ───────────────────────────────────────────────────────────


@dataclass
class FlopCount:
    matmul: float = 0.0
    elementwise: float = 0.0

    @property
    def total(self) -> float:
        return self.matmul + self.elementwise

    def __add__(self, other: FlopCount) -> FlopCount:
        return FlopCount(self.matmul + other.matmul, self.elementwise + other.elementwise)

    def __sub__(self, other: FlopCount) -> FlopCount:
        return FlopCount(self.matmul - other.matmul, self.elementwise - other.elementwise)

    def __mul__(self, times: float) -> FlopCount:
        return FlopCount(self.matmul * times, self.elementwise * times)

    __rmul__ = __mul__

    def __truediv__(self, d: float) -> FlopCount:
        return self * (1.0 / d)


def _tally(kind: str, n: float) -> None:
    if _STATE["on"] and n > 0:
        _STATE[kind] += int(n)


def _rewrap(obj):
    if isinstance(obj, np.ndarray) and not isinstance(obj, CountedArray):
        return obj.view(CountedArray)
    if isinstance(obj, (tuple, list)):
        return type(obj)(_rewrap(o) for o in obj)
    return obj


def _strip(obj):
    return obj.view(np.ndarray) if isinstance(obj, CountedArray) else obj


class CountedArray(np.ndarray):
    """ndarray that reports its arithmetic to the active FLOP counter."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        args = [_strip(i) for i in inputs]
        out = kwargs.get("out")
        if out is not None:
            kwargs["out"] = tuple(_strip(o) for o in out)
        result = getattr(ufunc, method)(*args, **kwargs)

        first = result[0] if isinstance(result, tuple) else result
        if method == "__call__":
            if ufunc.__name__ == "matmul":
                a = np.asarray(args[0])
                _tally("matmul", 2 * np.size(first) * (a.shape[-1] if a.ndim else 1))
            elif ufunc.__name__ not in _FREE_UFUNCS:
                _tally("elementwise", np.size(first))
        elif method == "reduce":
            _tally("elementwise", np.size(args[0]) - np.size(first))
        elif ufunc.__name__ not in _FREE_UFUNCS:
            _tally("elementwise", np.size(first))

        if out is not None:
            return out[0] if len(out) == 1 else out
        return _rewrap(result)

    def __array_function__(self, func, types, args, kwargs):
        result = super().__array_function__(func, types, args, kwargs)
        if func in (np.dot, np.vdot, np.inner):
            a = np.asarray(args[0])
            _tally("matmul", 2 * np.size(result) * (a.shape[-1] if a.ndim else 1))
        elif func is np.linalg.solve:  # NumPy drops the subclass inside, so count here
            n = np.asarray(args[0]).shape[-1]
            _tally("matmul", (2.0 / 3.0) * n**3 + 2.0 * n * np.size(result))
        return _rewrap(result)

    def dot(self, b, out=None):
        result = (
            super().dot(_strip(b), out=_strip(out)) if out is not None else super().dot(_strip(b))
        )
        _tally("matmul", 2 * np.size(result) * (self.shape[-1] if self.ndim else 1))
        return _rewrap(result)


_LEAF_TYPES = (str, bytes, int, float, complex, bool, type(None), np.generic)


def _taint(obj, seen: set):
    """Return ``obj`` with every ndarray replaced by a ``CountedArray`` view (in place for containers)."""
    if isinstance(obj, np.ndarray):
        return obj.view(CountedArray)
    if (
        isinstance(obj, (_LEAF_TYPES, np.random.Generator, type))
        or callable(obj)
        and not hasattr(obj, "__dict__")
    ):
        return obj
    if id(obj) in seen:
        return obj
    seen.add(id(obj))
    if isinstance(obj, list):
        obj[:] = [_taint(o, seen) for o in obj]
    elif isinstance(obj, dict):
        for k in obj:
            obj[k] = _taint(obj[k], seen)
    elif isinstance(obj, tuple):
        return tuple(_taint(o, seen) for o in obj)
    else:
        names = list(getattr(obj, "__dict__", {}))
        for klass in type(obj).__mro__:
            names += [s for s in getattr(klass, "__slots__", ()) if hasattr(obj, s)]
        for name in names:
            setattr(obj, name, _taint(getattr(obj, name), seen))
    return obj


def count_flops(fn: Callable, *args, **kwargs) -> FlopCount:
    """FLOPs of ``fn(*args, **kwargs)``, measured on deep copies of the arguments."""
    args, kwargs = copy.deepcopy((args, kwargs))
    seen: set = set()
    args = tuple(_taint(a, seen) for a in args)
    kwargs = {k: _taint(v, seen) for k, v in kwargs.items()}
    _STATE.update(on=True, matmul=0, elementwise=0)
    try:
        fn(*args, **kwargs)
    finally:
        _STATE["on"] = False
    return FlopCount(float(_STATE["matmul"]), float(_STATE["elementwise"]))


# ── memory ──────────────────────────────────────────────────────────────────


def peak_bytes(fn: Callable, *args, **kwargs) -> int:
    """Peak additional heap (bytes) allocated while running ``fn`` on copies of its arguments."""
    args, kwargs = copy.deepcopy((args, kwargs))
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return max(0, peak - base)


def peak_bytes_scaled(
    fn: Callable,
    args_for_rows: Callable[[int], tuple],
    n_rows: int,
    small: int = 16,
    large: int = 48,
) -> int:
    """Peak heap of ``fn`` on ``n_rows`` rows, extrapolated linearly from two small probes.

    Use for calls whose cost is a per-sample Python loop (too slow to probe on the full
    data) but whose working set grows with the number of rows.
    """
    p1 = peak_bytes(fn, *args_for_rows(small))
    p2 = peak_bytes(fn, *args_for_rows(large))
    return int(max(p2, p1 + (p2 - p1) / (large - small) * (n_rows - small)))


def split_tag(tag: str) -> tuple:
    """``<Dataset>_<Target>`` -> (dataset, target) using ``KNOWN_DATASETS``."""
    for d in KNOWN_DATASETS:
        if tag.startswith(d + "_"):
            return d, tag[len(d) + 1 :]
    return tag, "target"


def state_bytes(model) -> dict:
    """Split the model's arrays into parameters / optimiser state / other buffers."""
    out = {"n_params": 0, "param_bytes": 0, "optimizer_state_bytes": 0, "buffer_bytes": 0}
    seen: set = set()

    def walk(obj, name: str, in_opt: bool) -> None:
        if isinstance(obj, np.ndarray):
            if in_opt:
                out["optimizer_state_bytes"] += obj.nbytes
            elif name in PARAM_NAMES:
                out["param_bytes"] += obj.nbytes
                out["n_params"] += obj.size
            else:
                out["buffer_bytes"] += obj.nbytes
            return
        if isinstance(obj, float) and not in_opt and name in PARAM_NAMES:
            out["param_bytes"] += 8
            out["n_params"] += 1
            return
        if isinstance(obj, (_LEAF_TYPES, np.random.Generator, type)) or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple)):
            for o in obj:
                walk(o, name, in_opt)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, str(k), in_opt or str(k) in OPTIMIZER_NAMES)
        elif hasattr(obj, "__dict__") or hasattr(type(obj), "__slots__"):
            attrs = dict(getattr(obj, "__dict__", {}))
            for klass in type(obj).__mro__:
                for s in getattr(klass, "__slots__", ()):
                    if hasattr(obj, s):
                        attrs[s] = getattr(obj, s)
            for k, v in attrs.items():
                walk(v, k, in_opt or k in OPTIMIZER_NAMES)

    walk(model, "", False)
    out["model_state_bytes"] = (
        out["param_bytes"] + out["optimizer_state_bytes"] + out["buffer_bytes"]
    )
    out["serialized_model_bytes"] = len(pickle.dumps(model))
    return out


def process_memory() -> dict:
    """Current and lifetime-peak resident set size of this process, in MiB."""
    with open("/proc/self/statm") as f:
        rss_pages = int(f.read().split()[1])
    return {
        "rss_mb": rss_pages * resource.getpagesize() / 2**20,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


# ── per-run bookkeeping and output ──────────────────────────────────────────


class PerfRun:
    """Collects FLOPs/memory/time of one training run and writes it to ``performance/``.

    Typical use::

        run = PerfRun("my_project", "Diabetes", "Progress", "adam", arch)
        step = count_flops(lambda m, x, y: m.train_sample(x, y), model, x0, y0)
        for ep in ...:
            ...                                   # real training
            run.add("train", step, times=n_updates_this_epoch)
            run.end_epoch(ep)
        run.finish(model, inference=per_sample_cost, peak={"train_step": ...})
    """

    def __init__(
        self,
        project: str,
        dataset: str,
        output: str,
        mode: str,
        arch: str,
        out_dir: str = PERF_DIR,
        data: Iterable[np.ndarray] = (),
        progress_unit: str = "epoch",
    ):
        self.meta = {
            "project": project,
            "dataset": dataset,
            "output": output,
            "mode": mode,
            "architecture": arch,
        }
        self.out_dir = out_dir
        self.progress_unit = progress_unit  # what ``end_epoch`` counts: "epoch", "layer", ...
        self.data_bytes = int(sum(np.asarray(d).nbytes for d in data))
        self.phases: dict[str, FlopCount] = {}
        self.epochs: list[dict] = []
        self._t0 = time.perf_counter()
        self._rss0 = process_memory()["rss_mb"]

    def total(self) -> FlopCount:
        return sum(self.phases.values(), FlopCount())

    def add(self, phase: str, cost: FlopCount, times: float = 1.0) -> None:
        self.phases[phase] = self.phases.get(phase, FlopCount()) + cost * times

    def end_epoch(self, epoch: int) -> None:
        self.epochs.append(
            {
                self.progress_unit: epoch,
                "cumulative_flops": int(self.total().total),
                "elapsed_s": round(time.perf_counter() - self._t0, 3),
            }
        )

    def finish(
        self,
        model,
        inference: FlopCount | None = None,
        peak: dict | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Write ``<tag>_<mode>.json`` and upsert the row in ``performance_summary.csv``."""
        total = self.total()
        mem = process_memory()
        row = dict(self.meta)
        row.update(
            {
                "total_flops": int(total.total),
                "total_matmul_flops": int(total.matmul),
                "total_elementwise_flops": int(total.elementwise),
            }
        )
        for phase, c in self.phases.items():
            row[f"flops_{phase}"] = int(c.total)
        if inference is not None:
            row["inference_flops_per_sample"] = int(inference.total)
            row["inference_matmul_flops_per_sample"] = int(inference.matmul)
        row.update(state_bytes(model))
        row["data_bytes"] = self.data_bytes
        for name, value in (peak or {}).items():
            row[f"peak_{name}_bytes"] = int(value)
        row.update(extra or {})
        row.update(
            {
                "wall_time_s": round(time.perf_counter() - self._t0, 3),
                "rss_mb": round(mem["rss_mb"], 1),
                "rss_growth_mb": round(mem["rss_mb"] - self._rss0, 1),
                "peak_rss_mb": round(mem["peak_rss_mb"], 1),
            }
        )

        os.makedirs(self.out_dir, exist_ok=True)
        tag = f"{self.meta['dataset']}_{self.meta['output']}".replace(" ", "_")
        detail = dict(row, progress=self.epochs)
        with open(os.path.join(self.out_dir, f"{tag}_{self.meta['mode']}.json"), "w") as f:
            json.dump(detail, f, indent=2)
        _upsert_summary(os.path.join(self.out_dir, "performance_summary.csv"), row)
        print(
            f"  -> performance: {row['total_flops']:.3e} FLOPs total, "
            f"{row['model_state_bytes'] / 1024:.1f} KiB model state, "
            f"peak RSS {row['peak_rss_mb']:.0f} MiB  ({self.out_dir}/)"
        )
        return row


_KEY = ("project", "dataset", "output", "mode")


def _upsert_summary(path: str, row: dict) -> None:
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if tuple(r.get(k) for k in _KEY) != tuple(str(row[k]) for k in _KEY)
            ]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: tuple(r.get(k, "") for k in _KEY))
    columns = list(dict.fromkeys(list(row) + [c for r in rows for c in r]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="")
        w.writeheader()
        w.writerows(rows)
