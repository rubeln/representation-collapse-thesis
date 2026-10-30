"""
Local Residual Cascade (LRC) - a forward-only regressor
=======================================================
A re-implementation of the "progressive residual regression" idea: 
every layer is trained *only* from quantities that are available at that 
layer.  No signal is ever propagated backwards across a layer boundary - 
the representation entering layer ``l`` is treated as a constant 
(stop-gradient), so a single forward sweep per mini-batch is enough
to update the whole network.

Structure (``L`` hidden layers, widths ``hidden``)::

    u_0 = x                             (standardised inputs)
    u_l = [ s_{l-1} , x ]               input skip connection, l > 0
    z_l = u_l W_l + b_l
    h_l = leaky_relu(z_l)
    s_l = layer_norm(h_l)               representation passed on + head input
    r_l = s_l v_l + c_l                 local prediction head (scalar)

    y_hat = sum_l g_l * r_l             g_0 = 1, g_{l>0} = `shrink`

Residual cascade (the thing that keeps deep layers relevant)::

    t_0 = y
    t_l = t_{l-1} - g_{l-1} * r_{l-1}   target of layer l = what is still unexplained
    e_l = r_l - t_l                     purely local error of layer l

Per-layer local objective::

    L_l = 1/2 * mean(e_l^2)  +  lambda_var * var_hinge(s_l)  +  lambda_cov * cov_penalty(s_l)

and the parameters of layer ``l`` are moved along the gradient of ``L_l``
*through that layer only*:

    dL/ds_l = e_l v_l^T (+ anti-collapse terms)   <- v_l may be negative, in which
    dL/dz_l = layernorm_vjp(dL/ds_l) * leaky'     case the update flips sign for that
    dL/dW_l = u_l^T dL/dz_l                       unit (descent becomes ascent)

Differences to the earlier implementation in
``../f_once_progressive_residual_regression`` and why they matter:

1. **Correct local credit assignment.**  The old rule used
   ``d = e * 2 * h * relu'`` - the activation itself stood in for the head
   weights, so every unit was always pushed in the same direction and a
   *negative* head weight could never invert the update.  Here the head
   weights ``v_l`` appear in the update, so units that contribute negatively
   to the local prediction are pushed the opposite way.
2. **Anti-collapse regulariser (local, batch statistics only).**  A
   variance hinge plus an off-diagonal covariance penalty on ``s_l`` keeps the
   layer from spending all its units on a single direction - this is the
   "dimensional collapse" that makes greedy layer-wise training degenerate
   into "every layer repeats layer 0".  Both terms are computed from the
   layer's own mini-batch activations, so they stay local.
3. **Layer normalisation instead of L2-normalise-with-bias-neuron**, with its
   exact local vector-Jacobian product, and leaky ReLU so units cannot die.
4. **Mini-batch + per-parameter Adam, applied locally.**  Adam here is just a
   per-layer optimiser on a local gradient - no global objective is involved -
   and vectorised mini-batches replace the per-sample Python loop (orders of
   magnitude faster).
5. **Boosting-style shrinkage** (``shrink`` < 1) damps how much of a layer's
   prediction is removed from the residual, which stops deep layers from
   chasing noise amplified by the layers above.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


# ── normalisation helpers ───────────────────────────────────────────────────

def _layer_norm(a: np.ndarray):
    c = a - a.mean(axis=1, keepdims=True)
    sigma = np.sqrt((c * c).mean(axis=1, keepdims=True) + EPS)
    return c / sigma, sigma


def _layer_norm_vjp(g_s: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Gradient w.r.t. the pre-normalisation activations."""
    return (g_s
            - g_s.mean(axis=1, keepdims=True)
            - s * (g_s * s).mean(axis=1, keepdims=True)) / sigma


# ── local Adam state ────────────────────────────────────────────────────────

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


class _Layer:
    """One hidden layer plus its own local prediction head."""

    def __init__(self, fan_in: int, width: int, rng: np.random.Generator):
        self.W = rng.standard_normal((fan_in, width)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(width)
        self.v = rng.standard_normal(width) / np.sqrt(width)
        self.c = np.zeros(1)
        self.opt = {name: _Adam(getattr(self, name).shape) for name in ("W", "b", "v", "c")}


# ── the model ───────────────────────────────────────────────────────────────

class LocalResidualCascade:

    def __init__(self, in_size: int, hidden=(64, 32, 16), leak: float = 0.1,
                 shrink: float = 1.0, lambda_var: float = 0.1,
                 lambda_cov: float = 0.01, reg_cap: float = 1.0,
                 weight_decay: float = 0.0, grad_clip: float = 5.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.in_size = int(in_size)
        self.hidden = tuple(hidden)
        self.leak = float(leak)
        self.lambda_var = float(lambda_var)
        self.lambda_cov = float(lambda_cov)
        self.reg_cap = float(reg_cap)
        self.weight_decay = float(weight_decay)
        self._wd_step = self.weight_decay
        self.grad_clip = float(grad_clip)
        self.gains = np.array([1.0] + [float(shrink)] * (len(self.hidden) - 1))
        self.layers = [
            _Layer(self.in_size if i == 0 else self.hidden[i - 1] + self.in_size, w, rng)
            for i, w in enumerate(self.hidden)
        ]
        self.active_depth = len(self.layers)   # how many cascade terms inference sums up

    def set_steps_per_epoch(self, steps: int) -> None:
        """``weight_decay`` is given per epoch; spread it over that epoch's updates.

        Without this, datasets with many mini-batches per epoch would be decayed
        orders of magnitude harder than small ones for the same setting.
        """
        self._wd_step = self.weight_decay / max(1, int(steps))

    # ── forward ─────────────────────────────────────────────────────────────

    def _forward(self, X: np.ndarray, cache: bool = False, depth: int | None = None):
        preds, caches = [], []
        s_prev = None
        for i, lay in enumerate(self.layers[:depth]):
            u = X if i == 0 else np.concatenate((s_prev, X), axis=1)
            z = u @ lay.W + lay.b
            h = np.where(z > 0.0, z, self.leak * z)
            s, sigma = _layer_norm(h)
            preds.append(s @ lay.v + lay.c[0])
            if cache:
                caches.append((u, z, s, sigma))
            s_prev = s
        return preds, caches

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict standardised targets for standardised features ``X`` (n, d)."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        preds, _ = self._forward(X, depth=self.active_depth)
        return sum(g * p for g, p in zip(self.gains, preds))

    def depth_profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """MSE of the cascade truncated after each layer - shows whether depth pays off."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        preds, _ = self._forward(X)
        out, running = [], np.zeros(len(X))
        for g, p in zip(self.gains, preds):
            running = running + g * p
            out.append(float(np.mean((running - y) ** 2)))
        return np.array(out)

    def select_depth(self, X_val: np.ndarray, y_val: np.ndarray) -> int:
        """Keep only the cascade prefix that helps on held-out data.

        On noisy or near-linear problems the last layer can add more variance
        than it removes; truncating is a one-shot model-selection step and
        does not introduce any cross-layer gradient.
        """
        self.active_depth = int(np.argmin(self.depth_profile(X_val, y_val))) + 1
        return self.active_depth

    # ── local training ──────────────────────────────────────────────────────

    def _anti_collapse_grad(self, s: np.ndarray):
        """Gradient of the variance-hinge + covariance penalty w.r.t. ``s``.

        Both terms only use statistics of this layer's own mini-batch, so the
        update stays local.  Returns ``None`` when the regulariser is disabled.
        """
        n, d = s.shape
        if n < 3 or (self.lambda_var == 0.0 and self.lambda_cov == 0.0):
            return None
        centred = s - s.mean(axis=0, keepdims=True)
        g = np.zeros_like(s)
        if self.lambda_var > 0.0:
            std = np.sqrt((centred * centred).sum(axis=0) / (n - 1) + EPS)
            # hinge at 1: units whose batch variance has collapsed get spread out again
            coef = np.where(std < 1.0, -self.lambda_var / (d * (n - 1) * std), 0.0)
            g += centred * coef
        if self.lambda_cov > 0.0:
            cov = (centred.T @ centred) / (n - 1)
            np.fill_diagonal(cov, 0.0)
            g += (4.0 * self.lambda_cov / (d * (n - 1))) * (centred @ cov)
        return g

    def _capped_reg_grad(self, s: np.ndarray, g_pred: np.ndarray):
        """Anti-collapse gradient, never allowed to outweigh the local task gradient.

        The regulariser does not shrink as the layer gets better at its residual,
        so without the cap it would take over the representation late in training.
        """
        g_reg = self._anti_collapse_grad(s)
        if g_reg is None or self.reg_cap <= 0.0:
            return 0.0
        limit = self.reg_cap * float(np.linalg.norm(g_pred))
        norm = float(np.linalg.norm(g_reg))
        return g_reg * (limit / norm) if norm > limit > 0.0 else g_reg

    def _apply(self, lay: _Layer, grads: dict, lr: float) -> None:
        for name, grad in grads.items():
            norm = float(np.linalg.norm(grad))
            if norm > self.grad_clip:
                grad = grad * (self.grad_clip / norm)
            param = getattr(lay, name)
            param[...] += lay.opt[name].delta(grad, lr)
            if self._wd_step > 0.0 and name in ("W", "v"):
                param *= 1.0 - lr * self._wd_step   # decoupled, AdamW-style

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float) -> float:
        """One local update of every layer from a single forward sweep."""
        n = X.shape[0]
        preds, caches = self._forward(X, cache=True)
        target = np.asarray(y, dtype=np.float64).copy()
        loss = 0.0

        for lay, (u, z, s, sigma), r, gain in zip(self.layers, caches, preds, self.gains):
            e = r - target                     # local error: this layer's own residual
            loss += float(np.mean(e * e))
            e_mean = e / n

            g_pred = np.outer(e_mean, lay.v)   # negative v_j flips the update of unit j
            g_s = g_pred + self._capped_reg_grad(s, g_pred)
            g_z = _layer_norm_vjp(g_s, s, sigma) * np.where(z > 0.0, 1.0, self.leak)
            self._apply(lay, {
                "W": u.T @ g_z,
                "b": g_z.sum(axis=0),
                "v": s.T @ e_mean,
                "c": np.array([e_mean.sum()]),
            }, lr)

            target = target - gain * r         # stop-gradient: next layer sees a constant
        return loss
