"""Optional variants of the spiking classifier. Same layers and parameter count (16,836).

memory  hidden neurons get fixed membrane time constants spread over 10-300 ms (default: all 10 ms)
peak    the readout is a 200 ms leaky trace pooled over time with log-mean-exp, so short loud
        events are not averaged away (default: plain mean over the clip)
With both off this equals ``FastSpikingNetwork``. Graded input needs no kernel change.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit

from .config import SNNConfig
from .fast_snn import FastSpikingNetwork, flush_denormals

TAU_RANGE_MS = (10.0, 300.0)
READOUT_TAU_MS = 200.0
POOL_SHARPNESS = 2.0


@njit(cache=True, nogil=True, fastmath={"contract"})
def _run(x, W1, b1, W2, b2, W3, b3, a1, a2, rho, gin, vth, v1p, v2p, tr):
    """Fill membrane potentials before reset (v1p, v2p) and the readout trace (tr). Returns spike counts."""
    T, n0 = x.shape
    n1, n2, n3 = b1.size, b2.size, b3.size
    v1 = np.zeros(n1, np.float32); v2 = np.zeros(n2, np.float32); v3 = np.zeros(n3, np.float32)
    i1 = np.empty(n1, np.float32); i2 = np.empty(n2, np.float32); i3 = np.empty(n3, np.float32)
    one = np.float32(1.0)
    c1 = 0
    c2 = 0
    for t in range(T):
        i1[:] = b1
        for j in range(n0):
            a = x[t, j]
            if a != 0.0:
                for h in range(n1):
                    i1[h] += a * W1[j, h]
        for h in range(n1):
            v1[h] = a1[h] * v1[h] + (one - a1[h]) * i1[h]
            v1p[t, h] = v1[h]
        i2[:] = b2
        for h in range(n1):
            if v1[h] >= vth:
                c1 += 1
                v1[h] = 0.0
                for k in range(n2):
                    i2[k] += W2[h, k]
        for h in range(n2):
            v2[h] = a2[h] * v2[h] + (one - a2[h]) * i2[h]
            v2p[t, h] = v2[h]
        i3[:] = b3
        for h in range(n2):
            if v2[h] >= vth:
                c2 += 1
                v2[h] = 0.0
                for k in range(n3):
                    i3[k] += W3[h, k]
        for k in range(n3):
            v3[k] = rho * v3[k] + gin * i3[k]
            tr[t, k] = v3[k]
    return c1, c2


@njit(cache=True, nogil=True)
def _pool(tr, beta, z, att):
    """Clip score z and its derivative att[t, k] = dz_k / dtr[t, k]. beta 0: last value / T (mean readout)."""
    T, K = tr.shape
    for k in range(K):
        if beta == 0.0:
            z[k] = tr[T - 1, k] / T
            att[:, k] = 0.0
            att[T - 1, k] = 1.0 / T
            continue
        m = tr[0, k]
        for t in range(T):
            m = max(m, tr[t, k])
        s = 0.0
        for t in range(T):
            e = np.exp(np.float64(beta * (tr[t, k] - m)))
            att[t, k] = e
            s += e
        z[k] = m + np.log(s / T) / beta
        for t in range(T):
            att[t, k] /= s


@njit(cache=True, nogil=True)
def _forward(x, W1, b1, W2, b2, W3, b3, a1, a2, rho, gin, vth, beta):
    B, T, _ = x.shape
    out = np.zeros((B, b3.size), np.float32)
    v1p = np.empty((T, b1.size), np.float32); v2p = np.empty((T, b2.size), np.float32)
    tr = np.empty((T, b3.size), np.float32); att = np.empty((T, b3.size), np.float32)
    c1 = 0
    c2 = 0
    for b in range(B):
        p, q = _run(x[b], W1, b1, W2, b2, W3, b3, a1, a2, rho, gin, vth, v1p, v2p, tr)
        _pool(tr, beta, out[b], att)
        c1 += p
        c2 += q
    return out, c1, c2


@njit(cache=True, nogil=True, fastmath={"contract"})
def _loss_grad(x, y, w, W1, b1, W2, b2, W3, b3, a1, a2, rho, gin, vth, beta, sa):
    B, T, n0 = x.shape
    n1, n2, n3 = b1.size, b2.size, b3.size
    W2T = W2.T.copy(); W3T = W3.T.copy()
    g1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
    g2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
    g3 = np.zeros_like(W3); gb3 = np.zeros_like(b3)
    v1p = np.empty((T, n1), np.float32); v2p = np.empty((T, n2), np.float32)
    tr = np.empty((T, n3), np.float32); att = np.empty((T, n3), np.float32)
    logits = np.zeros((B, n3), np.float32)
    dz = np.empty(n3, np.float32); di3 = np.empty(n3, np.float32)
    ds2 = np.empty(n2, np.float32); di2 = np.empty(n2, np.float32)
    ds1 = np.empty(n1, np.float32); di1 = np.empty(n1, np.float32)
    k0 = np.float32(sa / np.pi)
    one = np.float32(1.0); zero = np.float32(0.0)
    loss = 0.0
    for b in range(B):
        xb = x[b]
        z = logits[b]
        _run(xb, W1, b1, W2, b2, W3, b3, a1, a2, rho, gin, vth, v1p, v2p, tr)
        _pool(tr, beta, z, att)
        m = z.max()
        s = 0.0
        for k in range(n3):
            s += np.exp(np.float64(z[k] - m))
        for k in range(n3):
            p = np.exp(np.float64(z[k] - m)) / s
            if k == y[b]:
                loss -= w[y[b]] * np.log(max(p, 1e-12)) / B
                p -= 1.0
            dz[k] = p * w[y[b]] / B
        dv3 = np.zeros(n3, np.float32)
        c1 = np.zeros(n1, np.float32)
        c2 = np.zeros(n2, np.float32)
        for t in range(T - 1, -1, -1):
            ds2[:] = 0.0
            for k in range(n3):
                dv3[k] = rho * dv3[k] + dz[k] * att[t, k]
                di3[k] = gin * dv3[k]
                gb3[k] += di3[k]
                for h in range(n2):
                    ds2[h] += di3[k] * W3T[k, h]
            for h in range(n2):
                q = sa * (v2p[t, h] - vth)
                keep = zero if v2p[t, h] >= vth else one
                dv = ds2[h] * (k0 / (one + q * q)) + c2[h] * keep
                di2[h] = (one - a2[h]) * dv
                c2[h] = a2[h] * dv
                gb2[h] += di2[h]
            for h in range(n2):
                if v2p[t, h] >= vth:
                    for k in range(n3):
                        g3[h, k] += di3[k]
            ds1[:] = 0.0
            for k in range(n2):
                a = di2[k]
                for h in range(n1):
                    ds1[h] += a * W2T[k, h]
            for h in range(n1):
                q = sa * (v1p[t, h] - vth)
                keep = zero if v1p[t, h] >= vth else one
                dv = ds1[h] * (k0 / (one + q * q)) + c1[h] * keep
                di1[h] = (one - a1[h]) * dv
                c1[h] = a1[h] * dv
                gb1[h] += di1[h]
            for h in range(n1):
                if v1p[t, h] >= vth:
                    for k in range(n2):
                        g2[h, k] += di2[k]
            for j in range(n0):
                a = xb[t, j]
                if a != 0.0:
                    for h in range(n1):
                        g1[j, h] += a * di1[h]
    return loss, logits, g1, gb1, g2, gb2, g3, gb3


class ImprovedSpikingNetwork(FastSpikingNetwork):
    def __init__(self, cfg: Optional[SNNConfig] = None, memory: bool = False, peak: bool = False):
        super().__init__(cfg)
        c = self.cfg
        if not c.readout_normalize or c.readout_alpha != 1.0:
            raise ValueError("written for the default mean readout only")
        spread = lambda n: np.exp(-c.dt_ms / np.geomspace(*TAU_RANGE_MS, n)).astype(np.float32)
        flat = lambda n: np.full(n, c.alpha, np.float32)
        self.a1, self.a2 = (f(n) for f, n in ((spread if memory else flat, c.n_hidden1), (spread if memory else flat, c.n_hidden2)))
        rho = np.exp(-c.dt_ms / READOUT_TAU_MS) if peak else 1.0
        self.readout = [np.float32(v) for v in (rho, 1.0 - rho if peak else 1.0 - c.alpha)]
        self.beta = np.float32(POOL_SHARPNESS if peak else 0.0)

    def _args(self):
        p = self.params
        return ([p[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")]
                + [self.a1, self.a2, *self.readout, np.float32(self.cfg.v_threshold), self.beta])

    def forward(self, x: np.ndarray, record: bool = False) -> Dict:
        if record or self.soft_spikes or not self.use_reset:
            raise NotImplementedError("compiled inference only")
        xb = np.ascontiguousarray(self._as_batch(x))
        with flush_denormals():
            z, c1, c2 = _forward(xb, *self._args())
        cells = max(xb.shape[0] * xb.shape[1], 1)
        return {"logits": z, "hidden1_rate": c1 / (cells * self.cfg.n_hidden1), "hidden2_rate": c2 / (cells * self.cfg.n_hidden2)}

    def loss_and_grads(self, x, y, class_weights=None) -> Tuple[float, Dict, np.ndarray]:
        xb = np.ascontiguousarray(self._as_batch(x))
        c = self.cfg
        w = np.ones(c.n_classes) if class_weights is None else np.asarray(class_weights, np.float64)
        with flush_denormals():
            loss, logits, *g = _loss_grad(xb, np.asarray(y, np.int64), w, *self._args(), np.float32(c.surrogate_alpha))
        grads = dict(zip(("W1", "b1", "W2", "b2", "W3", "b3"), g))
        for k in ("W1", "W2", "W3"):
            grads[k] += c.weight_decay * self.params[k]
        return loss, grads, logits
