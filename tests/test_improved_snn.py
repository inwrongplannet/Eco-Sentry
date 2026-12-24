import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_final_runner import toy
from ecosentry.arch4_training import calibrate_initialization, train_snn
from ecosentry.config import SNNConfig
from ecosentry.fast_snn import FastSpikingNetwork
from ecosentry.improved_snn import ImprovedSpikingNetwork, POOL_SHARPNESS, READOUT_TAU_MS

CFG = SNNConfig(weight_decay=0.0)


def reference(m, x, y, w, peak):
    """Independent step-by-step version in double precision: loss and all gradients."""
    P = {k: v.astype(np.float64) for k, v in m.params.items()}
    B, T, _ = x.shape
    a1, a2 = m.a1.astype(np.float64), m.a2.astype(np.float64)
    v1 = np.zeros((B, 128)); v2 = np.zeros((B, 64)); v3 = np.zeros((B, 4))
    rho, g = [float(v) for v in m.readout]
    H = []
    for t in range(T):
        v1 = a1 * v1 + (1 - a1) * (x[:, t] @ P["W1"] + P["b1"]); u1 = v1; s1 = (v1 >= 1) * 1.0; v1 = v1 * (1 - s1)
        v2 = a2 * v2 + (1 - a2) * (s1 @ P["W2"] + P["b2"]); u2 = v2; s2 = (v2 >= 1) * 1.0; v2 = v2 * (1 - s2)
        v3 = rho * v3 + g * (s2 @ P["W3"] + P["b3"])
        H.append((u1, s1, u2, s2, v3))
    tr = np.array([h[4] for h in H])
    if peak:
        e = np.exp(POOL_SHARPNESS * tr)
        z, att = np.log(e.mean(0)) / POOL_SHARPNESS, e / e.sum(0)
    else:
        z, att = tr[-1] / T, np.zeros_like(tr)
        att[-1] = 1 / T
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    loss = -(w[y] * np.log(p[np.arange(B), y])).mean()
    dz = (p - np.eye(4)[y]) * w[y][:, None] / B
    G = {k: np.zeros_like(v) for k, v in P.items()}
    d3 = np.zeros((B, 4)); c2 = np.zeros((B, 64)); c1 = np.zeros((B, 128))
    sg = lambda u: (2 / np.pi) / (1 + (2 * (u - 1)) ** 2)
    for t in range(T - 1, -1, -1):
        u1, s1, u2, s2, _ = H[t]
        d3 = rho * d3 + dz * att[t]; i3 = g * d3
        G["W3"] += s2.T @ i3; G["b3"] += i3.sum(0)
        d2 = (i3 @ P["W3"].T) * sg(u2) + c2 * (1 - s2); i2 = (1 - a2) * d2; c2 = a2 * d2
        G["W2"] += s1.T @ i2; G["b2"] += i2.sum(0)
        d1 = (i2 @ P["W2"].T) * sg(u1) + c1 * (1 - s1); i1 = (1 - a1) * d1; c1 = a1 * d1
        G["W1"] += x[:, t].T @ i1; G["b1"] += i1.sum(0)
    return loss, z, G


def net(graded=False, **kw):
    x, y = toy()
    if graded:
        x = (x + np.random.default_rng(1).normal(0, 0.7, x.shape)).astype(np.float32)
    m = ImprovedSpikingNetwork(CFG, **kw)
    calibrate_initialization(m, x)
    return m, x, y


def test_options_off_equals_published_model():
    m, x, y = net()
    f = FastSpikingNetwork(CFG)
    f.params = m.params
    a, b = m.loss_and_grads(x, y), f.loss_and_grads(x, y)
    assert a[0] == pytest.approx(b[0], rel=1e-5)
    np.testing.assert_allclose(a[2], b[2], atol=1e-5)
    for k in b[1]:
        assert np.linalg.norm(a[1][k] - b[1][k]) <= 1e-3 * np.linalg.norm(b[1][k]) + 1e-9, k


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("graded", [False, True])
def test_matches_independent_reference(memory, peak, graded):
    m, x, y = net(graded, memory=memory, peak=peak)
    w = np.array([2.0, 1.0, 0.5, 0.7])
    loss, g, z = m.loss_and_grads(x, y, w)
    loss2, z2, g2 = reference(m, x, y, w, peak)
    assert loss == pytest.approx(loss2, rel=1e-3)
    np.testing.assert_allclose(z, z2, atol=2e-3)
    np.testing.assert_allclose(m.forward(x)["logits"], z, atol=1e-6)
    for k in g:
        assert np.linalg.norm(g[k] - g2[k]) <= 1e-2 * np.linalg.norm(g2[k]) + 1e-9, k
    assert m.n_parameters == 16836


def test_readout_gradient_by_finite_difference():
    """W3 only scales the readout, so its gradient is exact and checkable numerically."""
    m, x, y = net(peak=True, memory=True)
    _, g, _ = m.loss_and_grads(x, y)
    loss = lambda: reference(m, x, y, np.ones(4), True)[0]
    i = np.unravel_index(np.abs(g["W3"]).argmax(), g["W3"].shape)
    old = m.params["W3"][i]
    m.params["W3"][i] = old + 1e-2; up = loss()
    m.params["W3"][i] = old - 1e-2; dn = loss()
    assert (up - dn) / 2e-2 == pytest.approx(g["W3"][i], rel=2e-2)


def test_peak_readout_keeps_a_short_event():
    tr = np.zeros((1000, 1), np.float32)
    tr[500:530] = 6
    from ecosentry.improved_snn import _pool
    z, att = np.empty(1, np.float32), np.empty_like(tr)
    _pool(tr, np.float32(POOL_SHARPNESS), z, att)
    assert z[0] > 4 and tr.mean() < 0.2 and att.sum() == pytest.approx(1, abs=1e-4)


def test_all_three_learns():
    m, x, y = net(True, memory=True, peak=True)
    m, h = train_snn(x, y, x, y, SNNConfig(epochs=12), model=m, verbose=False, class_weights=np.ones(4))
    assert h.epoch_losses[-1] < h.epoch_losses[0]
