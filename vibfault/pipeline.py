"""End-to-end: generate data -> integer features -> train -> quantise -> evaluate."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fixedpoint import features
from .model import QuantModel, input_params, int_forward, quantise_input, quantise_mlp, train_float
from .signals import TEST_CONDITIONS, TRAIN, make_dataset

TRAIN_SEED = 1
TEST_SEEDS = {"in_range": 101, "low_snr": 202, "speed_out_of_range": 303}


@dataclass
class Split:
    frames: np.ndarray
    labels: np.ndarray
    rpm: np.ndarray
    snr: np.ndarray
    feats: np.ndarray
    x_q: np.ndarray | None = None


@dataclass
class Trained:
    clf: object
    qm: QuantModel
    train: Split
    tests: dict


def build_split(cond, per_class: int, seed: int) -> Split:
    frames, labels, rpm, snr = make_dataset(cond, per_class, seed)
    return Split(frames, labels, rpm, snr, features(frames))


def run(per_class_train: int = 600, per_class_test: int = 200, seed: int = 0) -> Trained:
    train = build_split(TRAIN, per_class_train, TRAIN_SEED)
    off, mul = input_params(train.feats)
    train.x_q = quantise_input(train.feats, off, mul)
    clf = train_float(train.x_q / 32.0, train.labels, seed=seed)
    qm = quantise_mlp(clf, train.x_q, off, mul)
    tests = {}
    for cond in TEST_CONDITIONS:
        s = build_split(cond, per_class_test, TEST_SEEDS[cond.name])
        s.x_q = quantise_input(s.feats, off, mul)
        tests[cond.name] = s
    return Trained(clf, qm, train, tests)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def evaluate(t: Trained) -> dict:
    out = {}
    for name, s in t.tests.items():
        p_float = t.clf.predict(s.x_q / 32.0)
        _, p_int = int_forward(t.qm, s.x_q)
        out[name] = {
            "n": int(len(s.labels)),
            "acc_float": float(np.mean(p_float == s.labels)),
            "acc_int8": float(np.mean(p_int == s.labels)),
            "float_int8_agreement": float(np.mean(p_float == p_int)),
            "confusion_int8": confusion(s.labels, p_int, 4).tolist(),
        }
    return out
