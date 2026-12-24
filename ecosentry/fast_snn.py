"""Compiled training/inference kernel for :class:`SpikingNetwork`.

Same equations as ``arch4_training.SpikingNetwork`` (LIF, detached reset, ArcTan
surrogate, integrating readout), looped per clip instead of per time step so numba
can skip silent inputs. Only rounding order differs; ``tests/test_final_runner.py``
checks both against each other.
"""
from __future__ import annotations

import ctypes
import platform
import sys
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit

from .arch4_training import SpikingNetwork


_LIBM = None
if sys.platform == "linux" and platform.machine() == "x86_64" and platform.libc_ver()[0] == "glibc":
    _LIBM = ctypes.CDLL("libm.so.6")


@contextmanager
def flush_denormals():
    """Treat subnormal floats (< 1.2e-38) as zero inside the block.

    Trained weights produce many of them and x86 handles each one ~100x slower,
    which made late epochs up to 12x slower. No effect on other platforms.
    """
    if _LIBM is None:
        yield
        return
    saved = (ctypes.c_uint32 * 8)()  # glibc x86-64 fenv_t: 28 bytes of x87 state, then MXCSR
    _LIBM.fegetenv(saved)
    fast = (ctypes.c_uint32 * 8)(*saved)
    fast[7] |= 0x8040  # FTZ | DAZ
    _LIBM.fesetenv(fast)
    try:
        yield
    finally:
        _LIBM.fesetenv(saved)


@njit(cache=True, nogil=True, fastmath={"contract"})
def _forward_clip(x, W1, b1, W2, b2, W3, b3, al, be, ra, vth, v1p, v2p, v3, rec):
    T, n0 = x.shape
    n1, n2, n3 = b1.size, b2.size, b3.size
    v1 = np.zeros(n1, np.float32)
    v2 = np.zeros(n2, np.float32)
    i1 = np.empty(n1, np.float32)
    i2 = np.empty(n2, np.float32)
    i3 = np.empty(n3, np.float32)
    c1 = 0
    c2 = 0
    for t in range(T):
        for h in range(n1):
            i1[h] = b1[h]
        for j in range(n0):
            a = x[t, j]
            if a != 0.0:
                for h in range(n1):
                    i1[h] += a * W1[j, h]
        for h in range(n2):
            i2[h] = b2[h]
        for h in range(n1):
            v1[h] = al * v1[h] + be * i1[h]
        if rec:
            for h in range(n1):
                v1p[t, h] = v1[h]
        for h in range(n1):
            if v1[h] >= vth:
                c1 += 1
                v1[h] = 0.0
                for k in range(n2):
                    i2[k] += W2[h, k]
        for h in range(n3):
            i3[h] = b3[h]
        for h in range(n2):
            v2[h] = al * v2[h] + be * i2[h]
        if rec:
            for h in range(n2):
                v2p[t, h] = v2[h]
        for h in range(n2):
            if v2[h] >= vth:
                c2 += 1
                v2[h] = 0.0
                for k in range(n3):
                    i3[k] += W3[h, k]
        for h in range(n3):
            v3[h] = ra * v3[h] + be * i3[h]
    return c1, c2


@njit(cache=True, nogil=True)
def _forward_batch(x, W1, b1, W2, b2, W3, b3, al, be, ra, vth):
    B = x.shape[0]
    out = np.zeros((B, b3.size), np.float32)
    d = np.empty((1, 1), np.float32)
    c1 = 0
    c2 = 0
    for b in range(B):
        a, c = _forward_clip(x[b], W1, b1, W2, b2, W3, b3, al, be, ra, vth, d, d, out[b], False)
        c1 += a
        c2 += c
    return out, c1, c2


@njit(cache=True, nogil=True, fastmath={"contract"})
def _loss_grad_batch(x, y, w, W1, b1, W2, b2, W3, b3, al, be, ra, vth, sa, norm):
    B, T, n0 = x.shape
    n1, n2, n3 = b1.size, b2.size, b3.size
    W2T = W2.T.copy()
    W3T = W3.T.copy()
    g1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
    g2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
    g3 = np.zeros_like(W3); gb3 = np.zeros_like(b3)
    v1p = np.empty((T, n1), np.float32)
    v2p = np.empty((T, n2), np.float32)
    logits = np.zeros((B, n3), np.float32)
    dv3 = np.empty(n3, np.float32); di3 = np.empty(n3, np.float32)
    ds2 = np.empty(n2, np.float32); di2 = np.empty(n2, np.float32)
    ds1 = np.empty(n1, np.float32); di1 = np.empty(n1, np.float32)
    k0 = np.float32(sa / np.pi)
    one = np.float32(1.0)
    loss = 0.0
    for b in range(B):
        xb = x[b]
        z = logits[b]
        _forward_clip(xb, W1, b1, W2, b2, W3, b3, al, be, ra, vth, v1p, v2p, z, True)
        if norm:
            for k in range(n3):
                z[k] /= np.float32(T)
        m = z.max()
        s = 0.0
        for k in range(n3):
            s += np.exp(np.float64(z[k] - m))
        for k in range(n3):
            p = np.exp(np.float64(z[k] - m)) / s
            if k == y[b]:
                loss -= w[y[b]] * np.log(max(p, 1e-12)) / B
                p -= 1.0
            dv3[k] = p * w[y[b]] / B
            if norm:
                dv3[k] /= np.float32(T)
        c1 = np.zeros(n1, np.float32)
        c2 = np.zeros(n2, np.float32)
        for t in range(T - 1, -1, -1):
            for h in range(n2):
                ds2[h] = 0.0
            for k in range(n3):
                di3[k] = be * dv3[k]
                gb3[k] += di3[k]
                for h in range(n2):
                    ds2[h] += di3[k] * W3T[k, h]
                dv3[k] = ra * dv3[k]
            for h in range(n2):
                q = sa * (v2p[t, h] - vth)
                keep = np.float32(0.0) if v2p[t, h] >= vth else one
                dv = ds2[h] * (k0 / (one + q * q)) + c2[h] * keep
                di2[h] = be * dv
                c2[h] = al * dv
                gb2[h] += di2[h]
            for h in range(n2):
                if v2p[t, h] >= vth:
                    for k in range(n3):
                        g3[h, k] += di3[k]
            for h in range(n1):
                ds1[h] = 0.0
            for k in range(n2):
                a = di2[k]
                for h in range(n1):
                    ds1[h] += a * W2T[k, h]
            for h in range(n1):
                q = sa * (v1p[t, h] - vth)
                keep = np.float32(0.0) if v1p[t, h] >= vth else one
                dv = ds1[h] * (k0 / (one + q * q)) + c1[h] * keep
                di1[h] = be * dv
                c1[h] = al * dv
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


class FastSpikingNetwork(SpikingNetwork):
    """Drop-in :class:`SpikingNetwork` using the compiled kernels."""

    def _args(self):
        p, c, f = self.params, self.cfg, np.float32
        return ([p[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")]
                + [f(c.alpha), f(1.0 - c.alpha), f(c.readout_alpha), f(c.v_threshold)])

    def forward(self, x: np.ndarray, record: bool = False) -> Dict:
        if record or self.soft_spikes or not self.use_reset:
            return super().forward(x, record)
        xb = np.ascontiguousarray(self._as_batch(x))
        with flush_denormals():
            v3, c1, c2 = _forward_batch(xb, *self._args())
        B, T, _ = xb.shape
        return {
            "logits": v3 / np.float32(T) if self.cfg.readout_normalize else v3,
            "hidden1_rate": c1 / max(B * T * self.cfg.n_hidden1, 1),
            "hidden2_rate": c2 / max(B * T * self.cfg.n_hidden2, 1),
        }

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray,
                       class_weights: Optional[np.ndarray] = None) -> Tuple[float, Dict, np.ndarray]:
        xb = np.ascontiguousarray(self._as_batch(x))
        c = self.cfg
        w = np.ones(c.n_classes) if class_weights is None else np.asarray(class_weights, np.float64)
        with flush_denormals():
            loss, logits, *g = _loss_grad_batch(xb, np.asarray(y, np.int64), w, *self._args(),
                                                np.float32(c.surrogate_alpha), bool(c.readout_normalize))
        grads = dict(zip(("W1", "b1", "W2", "b2", "W3", "b3"), g))
        if c.weight_decay:
            for k in ("W1", "W2", "W3"):
                grads[k] += c.weight_decay * self.params[k]
        return loss, grads, logits
