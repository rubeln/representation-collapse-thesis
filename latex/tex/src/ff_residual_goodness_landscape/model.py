"""
Residual Goodness Landscape - a Forward-Forward regressor (simplified)
======================================================================
Hinton-style Forward-Forward (a goodness function, contrast between good and
bad data, purely local updates, no backprop) adapted to regression, with
input skip connections into every layer and a residual cascade.

This is the reduced version of ``../ff_residual_goodness_landscape_opt``: no
bias, no two-hot targets, no learning-rate schedule, no weight decay, no
gradient clipping and no padding of the candidate range.

What each layer does
--------------------
Layer ``l`` receives a *context* (the previous layer's representation plus the
raw inputs) and a *candidate value* ``c`` for the residual it is responsible
for, and answers one question: "does ``c`` fit this input?"::

    u   = [ context , phi(c) ]            phi: Gaussian population code
    h   = relu(u W)
    G   = mean(h^2)                       goodness

    context_0     = x
    context_{l>0} = [ layer_norm(relu(context_{l-1} W_ctx)) , x ]     skip connection

Candidates
----------
Every layer has its own grid of ``n_grid`` evenly spaced candidate values
spanning the [0.1 %, 99.9 %] quantile range of the residual it is trained on.
A candidate is fed to the layer as ``n_bumps`` Gaussian activations whose
centres are spread evenly over the same range (population coding).  The code
of a grid value depends only on its *relative* position in the range (grid and
centres are both ``linspace(lo, hi)`` and the bump width is proportional to the
centre spacing, so ``lo`` and ``hi`` cancel): ``grid_phi`` is therefore built
once on the unit interval and stays valid when the range is re-fitted.

Contrastive objective
---------------------
The positive is the grid value nearest to the true residual ``r``; the other
``n_grid - 1`` grid values are negatives for the same input.  Their goodness
values are contrasted through a softmax with a cross-entropy loss::

    p_k = softmax_k(beta * G(x, c_k))
    L   = - log p_{k*(r)}

``dL/dG_k = beta (p_k - [k = k*])`` and ``dG/dW = u^T (2h / width)`` are local
to the layer: its context and its target are treated as constants (stop-
gradient), so no error is propagated across a layer boundary.  Weights are
updated with Adam on mini-batches.

Simultaneous local training (no frozen layers)
----------------------------------------------
All layers are trained at the same time, in one epoch loop, and none is ever
frozen.  For every mini-batch the layers are visited in order with their
*current* weights (``train_batch``): layer ``l`` takes its context and residual
target from the pre-update forward pass of layer ``l - 1`` and is then updated
from its own local loss only.  Consequently the input and the target of every
layer except the first are *non-stationary*: they keep changing while the layers
below them learn.  A layer's candidate range is therefore re-fitted to its
current residual at the start of every epoch (``refresh_ranges``).

Readout and cascade
-------------------
The layer's prediction is the goodness-weighted mean over the grid,
``sum_k p_k c_k``.  Layer 0 is trained on ``y``; layer ``l`` is trained on what
the layers before it currently leave unexplained, ``r_{l+1} = r_l - readout_l``,
computed online from the same forward pass as the layer's update.  Inference
uses all layers.

Ablation switches (bridge controls, see ``VARIANTS``)
-----------------------------------------------------
Both are off in the main method (``residual=True, skip=True``) and exist only to
find out which of the two ingredients is responsible for the gain over a plain
local goodness classifier:

* ``skip=False`` (**RGL-NoSkip**): for ``l > 0`` the layer context is the previous
  layer's LayerNorm output only, ``u_l = h_{l-1}``; the raw input ``x`` is no longer
  concatenated, so the layer's fan-in is ``hidden[l-1] + n_bumps`` and
  ``ctx_dim(l)`` adapts.  Residual cascade targets stay active.
* ``residual=False`` (**RGL-NoResidual**): every layer is trained on the original
  target, ``t_l = y`` for all ``l``, instead of ``t_l = t_{l-1} - readout_{l-1}``.
  Candidate grid (from the quantile range of ``y``), population code (K bumps),
  ``n_grid``, LayerNorm context, skip connections, Adam and mini-batches are
  unchanged.  Because every layer now predicts ``y`` itself, summing the layer
  readouts would count ``y`` ``L`` times; the network output is therefore the
  **mean of the layer readouts** (``noresidual_readout="mean"``, default; an
  ensemble of the ``L`` depth-wise predictions).  ``noresidual_readout="last"``
  uses the final layer's readout ``r_L`` only.  ``depth_profile`` truncates the
  same way (mean of the first ``l`` readouts, or the ``l``-th readout).
* ``residual=False, skip=False`` (**RGL-NoResidual-NoSkip**): both of the above at once.  Every layer is trained on
  ``y`` and sees only the previous layer's LayerNorm output (``ctx_dim(l) = hidden[l-1]``); the network output is the
  same mean of the layer readouts as in RGL-NoResidual.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
RANGE_QUANTILE = 0.001  # candidate range = [q, 1 - q] quantiles of the residual

# name of every model variant -> (residual cascade targets, input skip connections)
VARIANTS = {
    "rgl": (True, True),  # the main method
    "noresidual": (False, True),  # RGL-NoResidual
    "noskip": (True, False),  # RGL-NoSkip
    "noresidual_noskip": (False, False),  # RGL-NoResidual-NoSkip: both ablations at once
}
NORESIDUAL_READOUTS = ("mean", "last")


def variant_mode(variant: str = "rgl", use_val_split: bool = False) -> str:
    """File-name suffix ("mode") of a run: ``forward_forward`` for the main method, ``forward_forward_<variant>`` for
    the ablations.  All of them fit on the whole 80 % training portion; ``..._val`` marks the control in which a
    validation holdout is carved out of it first (fit set = training portion minus the holdout)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choices: {sorted(VARIANTS)}")
    return (
        "forward_forward"
        + ("" if variant == "rgl" else f"_{variant}")
        + ("_val" if use_val_split else "")
    )


def layer_norm(a: np.ndarray) -> np.ndarray:
    c = a - a.mean(axis=1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=1, keepdims=True) + EPS)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class _Adam:
    __slots__ = ("m", "v", "t", "b1", "b2")

    def __init__(self, shape, b1: float = 0.9, b2: float = 0.999):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.b1, self.b2 = b1, b2

    def delta(self, grad: np.ndarray, lr: float) -> np.ndarray:
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * grad * grad
        m_hat = self.m / (1.0 - self.b1**self.t)
        v_hat = self.v / (1.0 - self.b2**self.t)
        return -lr * m_hat / (np.sqrt(v_hat) + EPS)


class _FFLayer:
    def __init__(
        self,
        ctx_dim: int,
        width: int,
        target: np.ndarray,
        n_bumps: int,
        n_grid: int,
        rng: np.random.Generator,
    ):
        self.n_grid = int(n_grid)
        # code of every grid value on the unit interval: range-invariant, see the module docstring
        unit_grid = np.linspace(0.0, 1.0, self.n_grid)
        centers = np.linspace(0.0, 1.0, n_bumps)
        sigma = 0.75 * (centers[1] - centers[0])
        self.grid_phi = np.exp(-0.5 * ((unit_grid[:, None] - centers[None, :]) / sigma) ** 2)
        self.set_range(target)

        self.ctx_dim = int(ctx_dim)
        fan_in = self.ctx_dim + n_bumps
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.opt = _Adam(self.W.shape)

    def set_range(self, target: np.ndarray) -> None:
        """(Re-)fit the candidate grid to the [q, 1 - q] quantile range of ``target``."""
        lo, hi = np.quantile(target, [RANGE_QUANTILE, 1.0 - RANGE_QUANTILE])
        if hi - lo < 1e-9:  # constant target: keep a non-degenerate grid
            lo, hi = lo - 1e-6, hi + 1e-6
        self.grid = np.linspace(lo, hi, self.n_grid)

    def nearest(self, r: np.ndarray) -> np.ndarray:
        """Index of the grid value nearest to each ``r`` (the positive candidate)."""
        step = self.grid[1] - self.grid[0]
        k = np.rint((np.asarray(r, dtype=np.float64) - self.grid[0]) / step)
        return np.clip(k, 0, len(self.grid) - 1).astype(int)


class ResidualGoodnessFF:
    # class-level defaults so that checkpoints pickled before the ablation switches existed still load as the main method
    residual = True
    skip = True
    noresidual_readout = "mean"

    def __init__(
        self,
        in_size: int,
        hidden=(64, 32, 16),
        n_bumps: int = 16,
        n_grid: int = 41,
        sharpness: float = 4.0,
        seed: int = 42,
        residual: bool = True,
        skip: bool = True,
        noresidual_readout: str = "mean",
    ):
        if noresidual_readout not in NORESIDUAL_READOUTS:
            raise ValueError(f"noresidual_readout must be one of {NORESIDUAL_READOUTS}")
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.n_bumps = int(n_bumps)
        self.n_grid = int(n_grid)
        self.sharpness = float(sharpness)
        self.residual = bool(residual)  # False: every layer is trained on y (RGL-NoResidual)
        self.skip = bool(skip)  # False: layers > 0 see only the previous layer, not x (RGL-NoSkip)
        self.noresidual_readout = noresidual_readout
        self.rng = np.random.default_rng(seed)
        self.layers: list[_FFLayer] = []
        self.active_depth = 0

    # ── structure ───────────────────────────────────────────────────────────

    def ctx_dim(self, level: int) -> int:
        if level == 0:
            return self.in_size
        return self.hidden[level - 1] + (self.in_size if self.skip else 0)

    def add_layer(self, target: np.ndarray) -> _FFLayer:
        """Append the next cascade layer, its candidate grid fitted to the given residual."""
        level = len(self.layers)
        layer = _FFLayer(
            self.ctx_dim(level), self.hidden[level], target, self.n_bumps, self.n_grid, self.rng
        )
        self.layers.append(layer)
        self.active_depth = len(self.layers)
        return layer

    def init_layers(self, X: np.ndarray, y: np.ndarray, n_layers: int | None = None) -> None:
        """Create all layers before training: layer ``l``'s grid is fitted to the residual that the
        (still untrained) layers below it produce."""
        n_layers = len(self.hidden) if n_layers is None else int(n_layers)
        ctx, residual = X, y
        for level in range(n_layers):
            self.add_layer(residual)
            if level + 1 < n_layers:
                residual, ctx = self.advance(level, ctx, residual, X)

    def refresh_ranges(self, X: np.ndarray, y: np.ndarray) -> None:
        """Re-fit every layer's candidate range to its current residual (forward pass with the current
        weights, no learning).  The learned weights stay valid because ``grid_phi`` is range-invariant."""
        ctx, residual = X, y
        for level, layer in enumerate(self.layers):
            layer.set_range(residual)
            if level + 1 < len(self.layers):
                residual, ctx = self.advance(level, ctx, residual, X)

    def cascade_targets(self, X: np.ndarray, y: np.ndarray) -> list:
        """Per layer ``(context, residual target)`` of the inputs ``X`` under the current weights."""
        ctx, residual, out = X, y, []
        for level in range(len(self.layers)):
            out.append((ctx, residual))
            if level + 1 < len(self.layers):
                residual, ctx = self.advance(level, ctx, residual, X)
        return out

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def _z_ctx(layer: _FFLayer, ctx: np.ndarray) -> np.ndarray:
        """Pre-activation without any candidate value (the candidate slot is zero)."""
        return ctx @ layer.W[: layer.ctx_dim]

    def next_context(self, z_ctx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Representation handed to the next layer: candidate-free, plus the skip connection (unless ``skip=False``)."""
        h = layer_norm(np.maximum(0.0, z_ctx))
        return np.concatenate((h, X), axis=1) if self.skip else h

    def next_target(self, target: np.ndarray, p: np.ndarray, layer: _FFLayer) -> np.ndarray:
        """Target of the next layer given this layer's distribution ``p`` over its grid: what is left unexplained
        (residual cascade), or the unchanged original target ``y`` when ``residual=False``."""
        return target - p @ layer.grid if self.residual else target

    # ── local training of the layers ────────────────────────────────────────

    def _forward_step(self, layer: _FFLayer, ctx_b: np.ndarray, k_b: np.ndarray):
        """Contrastive goodness loss of one batch over all candidates, its local gradient, the layer's
        distribution over its grid and its candidate-free pre-activation (all from the same forward pass)."""
        m, width = len(ctx_b), layer.W.shape[1]
        beta = self.sharpness
        z_ctx = self._z_ctx(layer, ctx_b)
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim :]  # (K, width)
        h = np.maximum(0.0, z_ctx[:, None, :] + z_lab[None, :, :])
        goodness = (h * h).mean(axis=2)  # (m, K)

        p = softmax(beta * goodness)
        rows = np.arange(m)
        loss = float(-np.log(p[rows, k_b] + EPS).sum())

        # dL/dG * dG/dh ; h is already 0 where the unit is off, so no relu mask
        dG = p.copy()
        dG[rows, k_b] -= 1.0
        g_z = (beta * dG / m)[:, :, None] * (2.0 / width) * h  # (m, K, width)
        grad_W = np.concatenate((ctx_b.T @ g_z.sum(axis=1), layer.grid_phi.T @ g_z.sum(axis=0)))
        return loss, grad_W, p, z_ctx

    def _local_step(self, layer: _FFLayer, ctx_b: np.ndarray, k_b: np.ndarray):
        """Loss of one batch and its local gradient (nothing flows to other layers)."""
        loss, grad_W, _, _ = self._forward_step(layer, ctx_b, k_b)
        return loss, grad_W

    def train_batch(self, X_b: np.ndarray, y_b: np.ndarray, lr: float) -> list:
        """One simultaneous update of all layers on a mini-batch; returns each layer's summed loss.

        Layers are visited in order with their current weights.  Layer ``l + 1`` takes its context and its
        residual target from layer ``l``'s *pre-update* forward pass (constants, no gradient), then every
        layer is updated from its own local loss only.
        """
        ctx, target, losses = X_b, y_b, []
        for level, layer in enumerate(self.layers):
            loss, grad_W, p, z_ctx = self._forward_step(layer, ctx, layer.nearest(target))
            if level + 1 < len(self.layers):
                next_target = self.next_target(target, p, layer)
                next_ctx = self.next_context(z_ctx, X_b)
            layer.W += layer.opt.delta(grad_W, lr)
            losses.append(loss)
            if level + 1 < len(self.layers):
                ctx, target = next_ctx, next_target
        return losses

    def train_epoch(
        self, X: np.ndarray, y: np.ndarray, lr: float, batch: int, rng: np.random.Generator
    ) -> np.ndarray:
        """One epoch of simultaneous training: refresh the candidate ranges, then one pass of mini-batches
        over the shuffled data.  Returns the mean loss per sample of every layer."""
        self.refresh_ranges(X, y)
        n = len(y)
        batch = min(batch, n)
        perm = rng.permutation(n)
        total = np.zeros(len(self.layers))
        for start in range(0, n - batch + 1, batch):  # an incomplete last batch is dropped
            idx = perm[start : start + batch]
            total += self.train_batch(X[idx], y[idx], lr)
        return total / (n // batch * batch)

    # ── readout: goodness-weighted mean over candidates ─────────────────────

    def goodness_grid(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        """Goodness of every candidate value on the layer's grid, shape (n, n_grid)."""
        layer = self.layers[level]
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim :]  # (n_grid, width)
        goodness = np.empty((len(z_ctx), len(layer.grid)))
        for k in range(len(layer.grid)):
            h = np.maximum(0.0, z_ctx + z_lab[k])
            goodness[:, k] = (h * h).mean(axis=1)
        return goodness

    def candidate_probs(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        """The layer's distribution over its candidate grid, shape (n, n_grid)."""
        return softmax(self.sharpness * self.goodness_grid(level, z_ctx))

    def readout(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        return self.candidate_probs(level, z_ctx) @ self.layers[level].grid

    def advance(self, level: int, ctx: np.ndarray, residual: np.ndarray, X: np.ndarray):
        """Next layer's target and context: subtract layer ``level``'s readout from the residual (unchanged target
        ``y`` when ``residual=False``, so its readout is not even needed) and build the next layer's context."""
        z_ctx = self._z_ctx(self.layers[level], ctx)
        if self.residual:
            residual = residual - self.readout(level, z_ctx)
        return residual, self.next_context(z_ctx, X)

    # ── inference ───────────────────────────────────────────────────────────

    def _cascade(self, X: np.ndarray, depth: int) -> list:
        """Per-layer predictions for the first ``depth`` layers."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out, ctx = [], X
        for level in range(depth):
            z_ctx = self._z_ctx(self.layers[level], ctx)
            out.append(self.readout(level, z_ctx))
            if level + 1 < depth:
                ctx = self.next_context(z_ctx, X)
        return out

    def cumulative_predictions(self, per_layer: list) -> np.ndarray:
        """Network output when the cascade is truncated after layer 1, 2, ..., L; shape (L, n).

        Main method / NoSkip: the sum of the layer readouts (each one predicts what the layers below leave over).
        NoResidual (every readout predicts ``y``): the mean of the first ``l`` readouts, or just the ``l``-th one
        with ``noresidual_readout="last"``."""
        stacked = np.asarray(per_layer)
        if self.residual:
            return np.cumsum(stacked, axis=0)
        if self.noresidual_readout == "last":
            return stacked
        return np.cumsum(stacked, axis=0) / np.arange(1, len(stacked) + 1)[:, None]

    def predict(self, X: np.ndarray) -> np.ndarray:
        per_layer = self._cascade(X, self.active_depth)
        if self.residual:
            return np.sum(per_layer, axis=0)
        return self.cumulative_predictions(per_layer)[-1]

    def depth_profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """MSE of the cascade truncated after each layer."""
        return np.array(
            [
                float(np.mean((pred - y) ** 2))
                for pred in self.cumulative_predictions(self._cascade(X, len(self.layers)))
            ]
        )
