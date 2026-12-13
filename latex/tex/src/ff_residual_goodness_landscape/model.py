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
Layer ``l`` receives a *context* (the previous layer's frozen representation
plus the raw inputs) and a *candidate value* ``c`` for the residual it is
responsible for, and answers one question: "does ``c`` fit this input?"::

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
centres are spread evenly over the same range (population coding).

Contrastive objective
---------------------
The positive is the grid value nearest to the true residual ``r``; the other
``n_grid - 1`` grid values are negatives for the same input.  Their goodness
values are contrasted through a softmax with a cross-entropy loss::

    p_k = softmax_k(beta * G(x, c_k))
    L   = - log p_{k*(r)}

``dL/dG_k = beta (p_k - [k = k*])`` and ``dG/dW = u^T (2h / width)`` are local
to the layer, so the layers below stay frozen and no error is propagated
backwards.  Weights are updated with Adam on mini-batches.

Readout and cascade
-------------------
The layer's prediction is the goodness-weighted mean over the grid,
``sum_k p_k c_k``.  Layer 0 is trained on ``y``; layer ``l`` is trained on
what the layers before it left unexplained.  Each layer keeps the epoch with
the lowest validation MSE, and the number of layers used at inference is
chosen on the validation split.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
RANGE_QUANTILE = 0.001    # candidate range = [q, 1 - q] quantiles of the residual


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
        m_hat = self.m / (1.0 - self.b1 ** self.t)
        v_hat = self.v / (1.0 - self.b2 ** self.t)
        return -lr * m_hat / (np.sqrt(v_hat) + EPS)


class _FFLayer:
    def __init__(self, ctx_dim: int, width: int, target: np.ndarray, n_bumps: int,
                 n_grid: int, rng: np.random.Generator):
        lo, hi = np.quantile(target, [RANGE_QUANTILE, 1.0 - RANGE_QUANTILE])
        self.grid = np.linspace(lo, hi, n_grid)
        centers = np.linspace(lo, hi, n_bumps)
        sigma = 0.75 * (centers[1] - centers[0])
        self.grid_phi = np.exp(-0.5 * ((self.grid[:, None] - centers[None, :]) / sigma) ** 2)

        self.ctx_dim = int(ctx_dim)
        fan_in = self.ctx_dim + n_bumps
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.opt = _Adam(self.W.shape)

    def nearest(self, r: np.ndarray) -> np.ndarray:
        """Index of the grid value nearest to each ``r`` (the positive candidate)."""
        step = self.grid[1] - self.grid[0]
        k = np.rint((np.asarray(r, dtype=np.float64) - self.grid[0]) / step)
        return np.clip(k, 0, len(self.grid) - 1).astype(int)


class ResidualGoodnessFF:

    def __init__(self, in_size: int, hidden=(64, 32, 16), n_bumps: int = 16,
                 n_grid: int = 41, sharpness: float = 4.0, seed: int = 42):
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.n_bumps = int(n_bumps)
        self.n_grid = int(n_grid)
        self.sharpness = float(sharpness)
        self.rng = np.random.default_rng(seed)
        self.layers: list[_FFLayer] = []
        self.active_depth = 0

    # ── structure ───────────────────────────────────────────────────────────

    def ctx_dim(self, level: int) -> int:
        return self.in_size if level == 0 else self.hidden[level - 1] + self.in_size

    def add_layer(self, target: np.ndarray) -> _FFLayer:
        """Append the next cascade layer, its candidate grid fitted to the current residual."""
        level = len(self.layers)
        layer = _FFLayer(self.ctx_dim(level), self.hidden[level], target,
                         self.n_bumps, self.n_grid, self.rng)
        self.layers.append(layer)
        self.active_depth = len(self.layers)
        return layer

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def _z_ctx(layer: _FFLayer, ctx: np.ndarray) -> np.ndarray:
        """Pre-activation without any candidate value (the candidate slot is zero)."""
        return ctx @ layer.W[:layer.ctx_dim]

    @staticmethod
    def next_context(z_ctx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Representation handed to the next layer: frozen, candidate-free, plus skip."""
        return np.concatenate((layer_norm(np.maximum(0.0, z_ctx)), X), axis=1)

    # ── local training of one layer ─────────────────────────────────────────

    def _local_step(self, layer: _FFLayer, ctx_b: np.ndarray, k_b: np.ndarray):
        """Contrastive goodness loss of one batch over all candidates and its local gradient."""
        m, width = len(ctx_b), layer.W.shape[1]
        beta = self.sharpness
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim:]                  # (K, width)
        h = np.maximum(0.0, self._z_ctx(layer, ctx_b)[:, None, :] + z_lab[None, :, :])
        goodness = (h * h).mean(axis=2)                                   # (m, K)

        p = softmax(beta * goodness)
        rows = np.arange(m)
        loss = float(-np.log(p[rows, k_b] + EPS).sum())

        # dL/dG * dG/dh ; h is already 0 where the unit is off, so no relu mask
        dG = p.copy()
        dG[rows, k_b] -= 1.0
        g_z = (beta * dG / m)[:, :, None] * (2.0 / width) * h             # (m, K, width)
        grad_W = np.concatenate((ctx_b.T @ g_z.sum(axis=1), layer.grid_phi.T @ g_z.sum(axis=0)))
        return loss, grad_W

    def train_step(self, layer: _FFLayer, ctx_b: np.ndarray, k_b: np.ndarray, lr: float) -> float:
        loss, grad_W = self._local_step(layer, ctx_b, k_b)
        layer.W += layer.opt.delta(grad_W, lr)
        return loss

    def train_layer(self, level: int, ctx: np.ndarray, target: np.ndarray,
                    lr: float, epochs: int, batch: int, rng: np.random.Generator,
                    val, log_every: int = 10) -> float:
        """Train one layer on its contrastive goodness objective.

        After every epoch the readout is evaluated on ``val = (ctx_val, target_val)``;
        the weights with the lowest validation MSE are kept.
        """
        layer = self.layers[level]
        k_all = layer.nearest(target)
        n = len(target)
        best = (np.inf, None, 0)

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n - batch + 1, batch):
                idx = perm[start:start + batch]
                total += self.train_step(layer, ctx[idx], k_all[idx], lr)
            mean_loss = total / (n // batch * batch)

            v = self.layer_mse(level, *val)
            if v < best[0]:
                best = (v, layer.W.copy(), ep)
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"    L{level + 1} epoch {ep:>3d}/{epochs}  loss={mean_loss:.4f}  "
                      f"val MSE={v:.4f}")

        layer.W[...] = best[1]
        print(f"    L{level + 1} restored checkpoint of epoch {best[2]}  (val MSE={best[0]:.4f})")
        return best[0]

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
        """MSE of one layer's readout against its residual."""
        pred = self.readout(level, self._z_ctx(self.layers[level], ctx))
        return float(np.mean((pred - target) ** 2))

    def advance(self, level: int, ctx: np.ndarray, residual: np.ndarray, X: np.ndarray):
        """Subtract layer ``level``'s readout from the residual and build the next context."""
        z_ctx = self._z_ctx(self.layers[level], ctx)
        return residual - self.readout(level, z_ctx), self.next_context(z_ctx, X)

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

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sum(self._cascade(X, self.active_depth), axis=0)

    def depth_profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """MSE of the cascade truncated after each layer."""
        return np.array([float(np.mean((pred - y) ** 2))
                         for pred in np.cumsum(self._cascade(X, len(self.layers)), axis=0)])

    def select_depth(self, X_val: np.ndarray, y_val: np.ndarray) -> int:
        self.active_depth = int(np.argmin(self.depth_profile(X_val, y_val))) + 1
        return self.active_depth
