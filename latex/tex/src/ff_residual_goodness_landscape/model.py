"""
Residual Goodness Landscape - a Forward-Forward regressor
=========================================================
Hinton-style Forward-Forward (positive/negative passes, a goodness function,
no backprop) adapted to regression, with the same two structural ideas as
``../fo_local_residual_cascade``: input skip connections into every layer
and a residual cascade, so deep layers stay relevant.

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

It is trained so that ``G`` is **high** for the true residual and **low** for
the negatives from ``generate_data.py`` (y +/- d, and a foreign target)::

    L_l = softplus(theta_l - G_pos) + mean_k softplus(G_neg_k - theta_l)

Everything in that expression is available inside the layer, so the update
``dL/dW = u^T (dL/dG * 2h / width)`` is purely local; the layers below are
frozen and no error is ever propagated backwards.

The three tweaks that make it work
----------------------------------
1. **Bump-coded candidate values.**  A scalar label squeezed into a single
   input channel is drowned out by ``d`` feature channels, and - worse - with
   a linear label channel the goodness ``sum(relu(.)^2)`` is *convex* in that
   scalar, so it cannot have an interior maximum at the true value.  Encoding
   the candidate as ``n_bumps`` Gaussian activations over the target range
   removes both problems: the layer can shape an arbitrary, peaked goodness
   profile over candidate values.
2. **Inference = argmax of the goodness over candidates.**  This is the direct
   analogue of Hinton's "try every label, keep the one with the highest
   goodness" rule.  The layer is scored on a grid of candidate values and the
   peak is refined by a parabola through its two neighbours.  The context part
   of the pre-activation does not depend on the candidate, so the whole grid
   costs one context matmul plus one small ``(n_bumps x width)`` matmul per
   grid point.
3. **Self-calibrating threshold.**  ``theta_l`` is an exponential moving
   average of the mean positive/negative goodness of the layer instead of a
   hand-tuned or probe-calibrated constant; it is treated as a constant in the
   gradient.  A layer therefore cannot "win" by inflating all goodness values.

The residual cascade: layer 0 is trained on ``y`` and predicts ``yhat_0``;
layer 1 is trained on ``y - yhat_0`` with freshly drawn negatives around that
residual, and so on.  Each layer's grid output is calibrated against its own
residual by a closed-form 1-D least-squares fit (``gain``/``offset``), which
compensates the systematic shrinkage of a grid argmax.  The prediction is the
sum over the cascade prefix selected on the validation split.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
BUMP_RANGE = 3.0          # candidate grid / bump centres span +/- 3 residual std


def layer_norm(a: np.ndarray) -> np.ndarray:
    c = a - a.mean(axis=1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=1, keepdims=True) + EPS)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))),
                    np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x))))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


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
    """Gaussian population code of a scalar over ``+/- BUMP_RANGE * scale``."""

    def __init__(self, scale: float, n_bumps: int):
        scale = max(float(scale), 1e-3)
        self.centers = np.linspace(-BUMP_RANGE, BUMP_RANGE, n_bumps) * scale
        self.sigma = (self.centers[1] - self.centers[0]) * 0.75

    def __call__(self, r: np.ndarray) -> np.ndarray:
        r = np.clip(np.asarray(r, dtype=np.float64), self.centers[0], self.centers[-1])
        d = (r[:, None] - self.centers[None, :]) / self.sigma
        return np.exp(-0.5 * d * d)


class _FFLayer:
    def __init__(self, ctx_dim: int, width: int, scale: float, n_bumps: int,
                 n_grid: int, rng: np.random.Generator):
        self.ctx_dim = int(ctx_dim)
        self.code = _BumpCode(scale, n_bumps)
        fan_in = self.ctx_dim + n_bumps
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(width)
        self.theta = None                      # EMA goodness threshold
        self.gain, self.offset = 1.0, 0.0      # calibration of the grid argmax
        self.grid = np.linspace(-BUMP_RANGE, BUMP_RANGE, n_grid) * max(float(scale), 1e-3)
        self.grid_phi = self.code(self.grid)
        self.opt_W = _Adam(self.W.shape)
        self.opt_b = _Adam(self.b.shape)


class ResidualGoodnessFF:

    def __init__(self, in_size: int, hidden=(64, 32, 16), n_bumps: int = 16,
                 n_grid: int = 41, theta_momentum: float = 0.98, sharpness: float = 1.0,
                 weight_decay: float = 0.0, grad_clip: float = 5.0, seed: int = 42):
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.n_bumps = int(n_bumps)
        self.n_grid = int(n_grid)
        self.theta_momentum = float(theta_momentum)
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

    def add_layer(self, scale: float) -> _FFLayer:
        """Append the next cascade layer, its bump code scaled to the current residual."""
        level = len(self.layers)
        layer = _FFLayer(self.ctx_dim(level), self.hidden[level], scale,
                         self.n_bumps, self.n_grid, self.rng)
        self.layers.append(layer)
        self.active_depth = len(self.layers)
        return layer

    # ── forward pieces ──────────────────────────────────────────────────────

    @staticmethod
    def _z_ctx(layer: _FFLayer, ctx: np.ndarray) -> np.ndarray:
        """Pre-activation without any candidate value (the label slot is zero)."""
        return ctx @ layer.W[:layer.ctx_dim] + layer.b

    @staticmethod
    def _goodness(layer: _FFLayer, z_ctx: np.ndarray, phi: np.ndarray):
        h = np.maximum(0.0, z_ctx + phi @ layer.W[layer.ctx_dim:])
        return (h * h).mean(axis=1), h

    def next_context(self, layer: _FFLayer, z_ctx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Representation handed to the next layer: frozen, candidate-free, plus skip."""
        return np.concatenate((layer_norm(np.maximum(0.0, z_ctx)), X), axis=1)

    # ── local training of one layer ─────────────────────────────────────────

    def train_layer(self, level: int, ctx: np.ndarray, r_pos: np.ndarray,
                    r_neg: np.ndarray, lr: float, epochs: int, batch: int,
                    rng: np.random.Generator, log_every: int = 10) -> float:
        layer = self.layers[level]
        phi_pos = layer.code(r_pos)
        phi_neg = [layer.code(r_neg[:, k]) for k in range(r_neg.shape[1])]
        width = layer.W.shape[1]
        n = len(r_pos)
        mean_loss = float("nan")

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                if len(idx) < 2:
                    continue
                m = len(idx)
                ctx_b = ctx[idx]
                z_ctx = self._z_ctx(layer, ctx_b)

                g_pos, h_pos = self._goodness(layer, z_ctx, phi_pos[idx])
                negatives = [self._goodness(layer, z_ctx, phi[idx]) for phi in phi_neg]
                theta = self._update_theta(layer, g_pos, negatives)
                beta = self.sharpness

                # dL/dG * dG/dh ; h is already 0 where the unit is off, so no relu mask
                g_z = (-beta * sigmoid(beta * (theta - g_pos)) / m)[:, None] * (2.0 / width) * h_pos
                grad_W = np.concatenate((ctx_b.T @ g_z, phi_pos[idx].T @ g_z))
                grad_b = g_z.sum(axis=0)
                loss = softplus(beta * (theta - g_pos)).sum()

                w = 1.0 / len(negatives)
                for (g_neg, h_neg), phi in zip(negatives, phi_neg):
                    g_zn = (w * beta * sigmoid(beta * (g_neg - theta)) / m)[:, None] * (2.0 / width) * h_neg
                    grad_W += np.concatenate((ctx_b.T @ g_zn, phi[idx].T @ g_zn))
                    grad_b += g_zn.sum(axis=0)
                    loss += w * softplus(beta * (g_neg - theta)).sum()

                self._apply(layer, grad_W, grad_b, lr)
                total += float(loss)

            mean_loss = total / n
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                sep = float(np.mean(g_pos) - np.mean([g for g, _ in negatives]))
                print(f"    L{level + 1} epoch {ep:>3d}/{epochs}  loss={mean_loss:.4f}  "
                      f"theta={layer.theta:.3f}  G_pos-G_neg={sep:+.3f}")
        return mean_loss

    def _update_theta(self, layer: _FFLayer, g_pos: np.ndarray, negatives) -> float:
        mid = 0.5 * (float(g_pos.mean()) + float(np.mean([g.mean() for g, _ in negatives])))
        layer.theta = mid if layer.theta is None else (
            self.theta_momentum * layer.theta + (1.0 - self.theta_momentum) * mid)
        return layer.theta

    def _apply(self, layer: _FFLayer, grad_W: np.ndarray, grad_b: np.ndarray, lr: float) -> None:
        for param, grad, opt in ((layer.W, grad_W, layer.opt_W), (layer.b, grad_b, layer.opt_b)):
            norm = float(np.linalg.norm(grad))
            if norm > self.grad_clip:
                grad = grad * (self.grad_clip / norm)
            param[...] += opt.delta(grad, lr)
        if self._wd_step > 0.0:
            layer.W *= 1.0 - lr * self._wd_step

    # ── readout: which candidate excites the layer most ─────────────────────

    def goodness_grid(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        """Goodness of every candidate value on the layer's grid, shape (n, n_grid)."""
        layer = self.layers[level]
        z_lab = layer.grid_phi @ layer.W[layer.ctx_dim:]          # (n_grid, width)
        goodness = np.empty((len(z_ctx), len(layer.grid)))
        for k in range(len(layer.grid)):
            h = np.maximum(0.0, z_ctx + z_lab[k])
            goodness[:, k] = (h * h).mean(axis=1)
        return goodness

    def readout(self, level: int, z_ctx: np.ndarray) -> np.ndarray:
        layer = self.layers[level]
        goodness = self.goodness_grid(level, z_ctx)

        k = goodness.argmax(axis=1)
        rows = np.arange(len(k))
        last = len(layer.grid) - 1
        left = goodness[rows, np.clip(k - 1, 0, last)]
        mid = goodness[rows, k]
        right = goodness[rows, np.clip(k + 1, 0, last)]
        denom = left - 2.0 * mid + right
        shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / np.where(denom == 0, 1.0, denom), 0.0)
        shift = np.clip(np.where((k > 0) & (k < last), shift, 0.0), -0.5, 0.5)
        step = layer.grid[1] - layer.grid[0]
        return layer.grid[k] + shift * step

    @staticmethod
    def calibrate(layer: _FFLayer, raw: np.ndarray, target: np.ndarray) -> None:
        """Closed-form 1-D least squares of the residual on this layer's grid output."""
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
