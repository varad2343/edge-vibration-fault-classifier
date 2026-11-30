"""Float MLP training, int8 post-training quantisation and the integer reference model.

Quantisation scheme (all symmetric, zero point 0):
  input   x_q = sat8(rshift_round((f - off_i) * mul_i, IN_SHIFT))   ~ standardised feature * 32
  dense   acc = bias_q + sum(W_q * x_q)                             int32
  hidden  y_q = sat(rshift_round(acc * m, sh), 0, 127)              ReLU folded into the clamp
  output  logits = acc of the last layer (int32), class = first argmax
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.neural_network import MLPClassifier

from .fixedpoint import rshift_round, sat

IN_SHIFT = 12
IN_SCALE = 32.0     # x_q = 32 * standardised feature, i.e. +/-4 sigma fills int8
HIDDEN = (32, 16)


@dataclass
class QuantModel:
    off: np.ndarray                 # int32 per feature
    mul: np.ndarray                 # int32 per feature
    weights: list = field(default_factory=list)   # int8 [out, in]
    biases: list = field(default_factory=list)    # int32 [out]
    req_mult: list = field(default_factory=list)  # int32, hidden layers only
    req_shift: list = field(default_factory=list)  # int, hidden layers only

    def save(self, path) -> None:
        d = {"off": self.off, "mul": self.mul,
             "req_mult": np.asarray(self.req_mult, np.int64), "req_shift": np.asarray(self.req_shift, np.int64)}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            d[f"w{i}"], d[f"b{i}"] = w, b
        np.savez(path, **d)

    @classmethod
    def load(cls, path) -> "QuantModel":
        z = np.load(path)
        n = sum(1 for k in z.files if k.startswith("w"))
        return cls(z["off"], z["mul"], [z[f"w{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)],
                   [int(v) for v in z["req_mult"]], [int(v) for v in z["req_shift"]])


def input_params(train_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train_feats.mean(axis=0)
    sigma = np.maximum(train_feats.std(axis=0), 1.0)
    off = np.round(mu).astype(np.int64)
    mul = np.round(IN_SCALE / sigma * (1 << IN_SHIFT)).astype(np.int64)
    # (f - off) * mul must fit int32 for every possible feature value 0..16383
    worst = np.maximum(np.abs(0 - off), np.abs(16383 - off)) * mul
    assert np.all(worst < 2**31 - 2**(IN_SHIFT - 1)), "input quantiser would overflow int32"
    return off, mul


def quantise_input(feats: np.ndarray, off: np.ndarray, mul: np.ndarray) -> np.ndarray:
    f = np.asarray(feats, np.int64)
    return sat(rshift_round((f - off[None, :]) * mul[None, :], IN_SHIFT), -128, 127)


def train_float(x_train: np.ndarray, y_train: np.ndarray, seed: int = 0) -> MLPClassifier:
    clf = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu", alpha=1e-3,
                        learning_rate_init=3e-3, max_iter=600, random_state=seed,
                        early_stopping=True, validation_fraction=0.15, n_iter_no_change=30)
    clf.fit(x_train, y_train)
    return clf


def quantise_multiplier(real: float) -> tuple[int, int]:
    """real ~= m * 2**-sh with m in [2**30, 2**31)."""
    assert 0 < real < 1
    mant, exp = np.frexp(real)          # real = mant * 2**exp, mant in [0.5, 1)
    m = int(round(mant * (1 << 31)))
    sh = 31 - int(exp)
    if m == 1 << 31:
        m //= 2
        sh -= 1
    assert 1 <= sh <= 62
    return m, sh


def quantise_mlp(clf: MLPClassifier, x_train_q: np.ndarray, off, mul) -> QuantModel:
    """Post-training quantisation calibrated on the (quantised) training inputs."""
    qm = QuantModel(off=off, mul=mul)
    s_in = 1.0 / IN_SCALE
    a = x_train_q * s_in
    n_layers = len(clf.coefs_)
    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        s_w = float(np.max(np.abs(w))) / 127.0
        w_q = np.clip(np.round(w.T / s_w), -127, 127).astype(np.int64)  # [out, in]
        b_q = np.round(b / (s_in * s_w)).astype(np.int64)
        assert np.all(np.abs(b_q) < 2**30)
        qm.weights.append(w_q)
        qm.biases.append(b_q)
        z = a @ w + b
        if i < n_layers - 1:
            z = np.maximum(z, 0.0)
            s_out = float(np.percentile(z, 99.9)) / 127.0 or 1.0
            m, sh = quantise_multiplier(s_in * s_w / s_out)
            qm.req_mult.append(m)
            qm.req_shift.append(sh)
            s_in = s_out
            a = z
    return qm


def int_forward(qm: QuantModel, x_q: np.ndarray):
    """Integer reference inference. Returns (logits int64 [M, C], class [M])."""
    h = np.asarray(x_q, np.int64)
    n_layers = len(qm.weights)
    for i in range(n_layers):
        acc = h @ qm.weights[i].T + qm.biases[i][None, :]
        assert np.all(np.abs(acc) < 2**31), "int32 accumulator overflow"
        if i < n_layers - 1:
            h = sat(rshift_round(acc * qm.req_mult[i], qm.req_shift[i]), 0, 127)
        else:
            return acc, np.argmax(acc, axis=1)  # numpy argmax returns the first max, as does the C
    raise AssertionError("unreachable")
