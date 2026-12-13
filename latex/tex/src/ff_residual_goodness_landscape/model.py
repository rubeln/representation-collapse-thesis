"""
Residual Goodness Landscape - a Forward-Forward regressor
=========================================================
Hinton-style Forward-Forward (a goodness function, contrast between good and
bad data, purely local updates, no backprop) adapted to regression, with the
same two structural ideas as ``../fo_local_residual_cascade``: input skip
connections into every layer and a residual cascade, so deep layers stay
relevant.

What each layer does
--------------------
Layer ``l`` receives a *context* (the previous layer's frozen representation
plus the raw inputs) and a *candidate value* ``c`` for the residual it is
responsible for, and answers one question: "does ``c`` fit this input?"::

    u   = [ context , bump(c) ]
    h   = relu(u W + b)
    G   = mean(h^2)                       goodness

    context_0     = x
    context_{l>0} = [ layer_norm(relu(z_ctx of layer l-1)) , x ]     skip connection

Contrastive objective
---------------------
For every sample the layer scores all ``K`` candidate values ``c_k`` of its
grid.  The *positive* data is the true residual ``r`` (two-hot encoded onto
its two neighbouring grid values, so its mean is exactly ``r``); every other
candidate is *negative* data for the same ``x`` - near-misses and far-away
values alike, so there is no hand-tuned negative sampler.  Goodness values of
the same sample are contrasted through a softmax (the multi-negative
generalisation of SymBa's ``softplus(G_neg - G_pos)``)::

    p_k = softmax_k(beta * G(x, c_k))
    L   = - sum_k t_k(r) log p_k

so the goodness must be **higher** for the true residual than for every
wrong candidate of the same input.  This is exactly the comparison that the
readout makes, so - unlike a per-sample threshold ``theta`` - training does
not waste capacity on making absolute goodness levels comparable across
inputs.  ``dL/dG_k = beta (p_k - t_k)`` is available inside the layer and
``dG/dW = u^T (2h / width)``, so the update is purely local; the layers below
are frozen and no error is propagated backwards.  Because the loss is a
proper scoring rule over the grid, the marginal-mean shortcut ("ignore x")
is never optimal - the only minimiser is the conditional distribution of
``r`` given ``x``.

Design choices
--------------
1. **Bump-coded candidate values.**  A scalar label squeezed into a single
   input channel is drowned out by ``d`` feature channels, and with a linear
   label channel ``sum(relu(.)^2)`` is *convex* in that scalar, so it cannot
   have an interior maximum at the true value.  ``n_bumps`` Gaussian
   activations over the residual's range let the layer shape an arbitrary,
   peaked goodness profile over candidate values.
2. **Data-driven candidate range.**  The grid / bump centres span the
   (robust) range of the residual the layer is trained on instead of a
   symmetric ``+/- 3 std`` window, so skewed targets are neither clipped nor
   is resolution wasted on values that never occur.
3. **Inference = goodness-weighted mean over candidates.**  The softmax of
   ``beta * G`` over the grid is the layer's distribution over candidate
   values; its mean is the MSE-optimal point estimate (the argmax / mode of a
   broad or multi-modal landscape is not, and is far noisier).  The context
   part of the pre-activation does not depend on the candidate, so the whole
   grid costs one context matmul plus one small ``(n_bumps x width)`` matmul.
4. **Validation checkpointing + cosine learning-rate decay** per layer.

The residual cascade: layer 0 is trained on ``y`` and predicts ``yhat_0``;
layer 1 is trained on ``y - yhat_0`` with its own candidate range, and so on.
Each layer's readout is calibrated against its own residual by a closed-form
1-D least-squares fit (``gain``/``offset``).  The prediction is the sum over
the cascade prefix selected on the validation split.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
RANGE_QUANTILE = 0.001    # candidate range = [q, 1 - q] quantiles of the residual ...
RANGE_PAD = 0.05          # ... widened by this fraction of its span on each side
LR_FLOOR = 0.1            # cosine decay ends at LR_FLOOR * lr


def layer_norm(a: np.ndarray) -> np.ndarray:
    c = a - a.mean(axis=1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=1, keepdims=True) + EPS)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def candidate_range(r: np.ndarray) -> tuple:
    lo, hi = np.quantile(np.asarray(r, dtype=np.float64), [RANGE_QUANTILE, 1.0 - RANGE_QUANTILE])
    lo, hi = float(lo), float(hi)
    if hi - lo < 1e-3:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 5e-4, mid + 5e-4
    pad = RANGE_PAD * (hi - lo)
    return lo - pad, hi + pad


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
        m_hat = self.m / (1.0 - self.b1 ** self.t)
        v_hat = self.v / (1.0 - self.b2 ** self.t)
        return -lr * m_hat / (np.sqrt(v_hat) + EPS)


class _BumpCode:
    """Gaussian population code of a scalar over ``[lo, hi]``."""

    def __init__(self, lo: float, hi: float, n_bumps: int):
        self.centers = np.linspace(lo, hi, n_bumps)
        self.sigma = (self.centers[1] - self.centers[0]) * 0.75

    def __call__(self, r: np.ndarray) -> np.ndarray:
        r = np.clip(np.asarray(r, dtype=np.float64), self.centers[0], self.centers[-1])
        d = (r[:, None] - self.centers[None, :]) / self.sigma
        return np.exp(-0.5 * d * d)


class _FFLayer:
    def __init__(self, ctx_dim: int, width: int, lo: float, hi: float, n_bumps: int,
                 n_grid: int, rng: np.random.Generator):
        self.ctx_dim = int(ctx_dim)
        self.code = _BumpCode(lo, hi, n_bumps)
        fan_in = self.ctx_dim + n_bumps
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(width)
        self.gain, self.offset = 1.0, 0.0      # calibration of the readout
        self.grid = np.linspace(lo, hi, n_grid)
        self.grid_phi = self.code(self.grid)
        self.opt_W = _Adam(self.W.shape)
        self.opt_b = _Adam(self.b.shape)

    def two_hot(self, r: np.ndarray) -> np.ndarray:
        """Target distribution over the grid whose mean is ``r`` (clipped to the grid)."""
        g = self.grid
        pos = (np.clip(np.asarray(r, dtype=np.float64), g[0], g[-1]) - g[0]) / (g[1] - g[0])
        k = np.clip(np.floor(pos).astype(int), 0, len(g) - 2)
        frac = np.clip(pos - k, 0.0, 1.0)
        t = np.zeros((len(k), len(g)))
        rows = np.arange(len(k))
        t[rows, k] = 1.0 - frac
        t[rows, k + 1] = frac
        return t


class ResidualGoodnessFF:

    def __init__(self, in_size: int, hidden=(64, 32, 16), n_bumps: int = 16,
                 n_grid: int = 41, sharpness: float = 1.0,
                 weight_decay: float = 0.0, grad_clip: float = 5.0, seed: int = 42):
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.n_bumps = int(n_bumps)
        self.n_grid = int(n_grid)
        self.sharpness = float(sharpness)
        self.weight_decay = float(weight_decay)
        self._wd_step = self.weight_decay
        self.grad_clip = float(grad_clip)
        self.rng = np.random.default_rng(seed)
        self.layers: list[_FFLayer] = []
        self.active_depth = 0

    def set_steps_per_epoch(self, steps: int) -> None:
        """``weight_decay`` is given per epoch; spread it over that epoch's updates."""
        self._wd_step = self.weight_decay / max(1, int(steps))

    # ── structure ───────────────────────────────────────────────────────────

    def ctx_dim(self, level: int) -> int:
        return self.in_size if level == 0 else self.hidden[level - 1] + self.in_size

    def add_layer(self, target: np.ndarray) -> _FFLayer:
        """Append the next cascade layer, its candidate range fitted to the current residual."""
        level = len(self.layers)
        lo, hi = candidate_range(target)
        layer = _FFLayer(self.ctx_dim(level), self.hidden[level], lo, hi,
                         self.n_bumps, self.n_grid, self.rng)
        self.layers.append(layer)
        self.active_depth = len(self.layers)
        return layer

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def _z_ctx(layer: _FFLayer, ctx: np.ndarray) -> np.ndarray:
        """Pre-activation without any candidate value (the label slot is zero)."""
        return ctx @ layer.W[:layer.ctx_dim] + layer.b

    def next_context(self, layer: _FFLayer, z_ctx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Representation handed to the next layer: frozen, candidate-free, plus skip."""
        return np.concatenate((layer_norm(np.maximum(0.0, z_ctx)), X), axis=1)

    # ── local training of one layer ─────────────────────────────────────────

    def _local_step(self, layer: _FFLayer, ctx_b: np.ndarray, t_b: np.ndarray):
        """Contrastive goodness loss of one batch over all candidates and its local gradient."""
        m, width = len(ctx_b), layer.W.shape[1]
        beta = self.sharpness
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim:]                  # (K, width)
        h = np.maximum(0.0, self._z_ctx(layer, ctx_b)[:, None, :] + z_lab[None, :, :])
        goodness = (h * h).mean(axis=2)                                   # (m, K)

        logits = beta * goodness
        logits = logits - logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(logits).sum(axis=1, keepdims=True))
        p = np.exp(logits - log_z)
        loss = float(-(t_b * (logits - log_z)).sum())

        # dL/dG * dG/dh ; h is already 0 where the unit is off, so no relu mask
        g_z = (beta * (p - t_b) / m)[:, :, None] * (2.0 / width) * h     # (m, K, width)
        grad_W = np.concatenate((ctx_b.T @ g_z.sum(axis=1), layer.grid_phi.T @ g_z.sum(axis=0)))
        grad_b = g_z.sum(axis=(0, 1))
        sep = float(((t_b - 1.0 / goodness.shape[1]) * goodness).sum() / m)
        return loss, grad_W, grad_b, sep

    @staticmethod
    def eval_epochs(epochs: int, eval_every: int) -> list:
        """Epochs after which the validation checkpoint is evaluated."""
        eval_every = max(1, int(eval_every))
        out = list(range(eval_every, epochs + 1, eval_every))
        if not out or out[-1] != epochs:
            out.append(epochs)
        return out

    def train_layer(self, level: int, ctx: np.ndarray, target: np.ndarray,
                    lr: float, epochs: int, batch: int, rng: np.random.Generator,
                    log_every: int = 10, val=None, eval_every: int = 5) -> float:
        """Train one layer on its contrastive goodness objective.

        ``val = (ctx_val, target_val)`` enables checkpointing: the weights with the
        lowest validation MSE of the readout are kept.
        """
        layer = self.layers[level]
        t_all = layer.two_hot(target)
        n = len(target)
        checkpoints = set(self.eval_epochs(epochs, eval_every)) if val is not None else set()
        best = (np.inf, None, 0)
        mean_loss = float("nan")

        for ep in range(1, epochs + 1):
            progress = (ep - 1) / max(1, epochs - 1)
            lr_ep = lr * (LR_FLOOR + (1.0 - LR_FLOOR) * 0.5 * (1.0 + np.cos(np.pi * progress)))
            perm = rng.permutation(n)
            total, sep_sum, n_seen = 0.0, 0.0, 0
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                if len(idx) < 2:
                    continue
                loss, grad_W, grad_b, sep = self._local_step(layer, ctx[idx], t_all[idx])
                self._apply(layer, grad_W, grad_b, lr_ep)
                total += loss
                sep_sum += sep * len(idx)
                n_seen += len(idx)

            mean_loss = total / max(1, n_seen)
            msg = ""
            if ep in checkpoints:
                v = self.layer_mse(level, *val)
                if v < best[0]:
                    best = (v, (layer.W.copy(), layer.b.copy()), ep)
                msg = f"  val MSE={v:.4f}"
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"    L{level + 1} epoch {ep:>3d}/{epochs}  loss={mean_loss:.4f}  "
                      f"G_pos-G_mean={sep_sum / max(1, n_seen):+.3f}  lr={lr_ep:.2e}{msg}")

        if best[1] is not None:
            layer.W[...], layer.b[...] = best[1]
            print(f"    L{level + 1} restored checkpoint of epoch {best[2]}  (val MSE={best[0]:.4f})")
        return mean_loss

    def _apply(self, layer: _FFLayer, grad_W: np.ndarray, grad_b: np.ndarray, lr: float) -> None:
        for param, grad, opt in ((layer.W, grad_W, layer.opt_W), (layer.b, grad_b, layer.opt_b)):
            norm = float(np.linalg.norm(grad))
            if norm > self.grad_clip:
                grad = grad * (self.grad_clip / norm)
            param[...] += opt.delta(grad, lr)
        if self._wd_step > 0.0:
            layer.W *= 1.0 - lr * self._wd_step

    # ── readout: goodness-weighted mean over candidates ─────────────────────

    def goodness_grid(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        """Goodness of every candidate value on the layer's grid, shape (n, n_grid)."""
        layer = self.layers[level]
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim:]          # (n_grid, width)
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

    def layer_mse(self, level: int, ctx: np.ndarray, target: np.ndarray) -> float:
        """MSE of the (uncalibrated) readout of one layer against its residual."""
        pred = self.readout(level, self._z_ctx(self.layers[level], ctx))
        return float(np.mean((pred - target) ** 2))

    @staticmethod
    def calibrate(layer: _FFLayer, raw: np.ndarray, target: np.ndarray) -> None:
        """Closed-form 1-D least squares of the residual on this layer's readout."""
        var = float(np.var(raw))
        if var < 1e-12:
            layer.gain, layer.offset = 0.0, float(np.mean(target))
            return
        layer.gain = float(np.cov(raw, target, bias=True)[0, 1] / var)
        layer.offset = float(np.mean(target) - layer.gain * np.mean(raw))

    # ── inference ───────────────────────────────────────────────────────────

    def _cascade(self, X: np.ndarray, depth: int) -> list:
        """Per-layer calibrated predictions for the first ``depth`` layers."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out, ctx = [], X
        for level in range(depth):
            layer = self.layers[level]
            z_ctx = self._z_ctx(layer, ctx)
            out.append(layer.gain * self.readout(level, z_ctx) + layer.offset)
            if level + 1 < depth:
                ctx = self.next_context(layer, z_ctx, X)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sum(self._cascade(X, self.active_depth), axis=0)

    def depth_profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """MSE of the cascade truncated after each layer."""
        running = np.zeros(len(np.atleast_2d(X)))
        out = []
        for part in self._cascade(X, len(self.layers)):
            running = running + part
            out.append(float(np.mean((running - y) ** 2)))
        return np.array(out)

    def select_depth(self, X_val: np.ndarray, y_val: np.ndarray) -> int:
        self.active_depth = int(np.argmin(self.depth_profile(X_val, y_val))) + 1
        return self.active_depth
