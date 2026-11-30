"""Synthetic motor vibration generator.

All data in this project is SYNTHETIC. The models below are simplified
textbook signatures, not recordings from a real machine:

* healthy            - small 1x running-speed component, tiny 2x/3x, noise
* imbalance          - dominant 1x component
* misalignment       - strong 2x (and 3x) relative to 1x
* bearing_outer_race - healthy base plus an impulse train at the outer-race
                       defect frequency (BPFO ~ 3.58 x shaft speed) where each
                       impact rings a structural resonance (1.1-1.6 kHz)

Output frames are int16, as an ADC would deliver them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import CLASSES, FS_HZ, N_FFT

BPFO_ORDER = 3.58  # outer-race defect frequency as a multiple of shaft speed
FULL_SCALE_G = 4.0  # +/- 4 g maps onto the int16 range


@dataclass(frozen=True)
class Condition:
    """A sampling condition for a dataset split."""

    name: str
    rpm_ranges: tuple[tuple[float, float], ...]
    snr_db: tuple[float, float]


TRAIN = Condition("train", ((1200.0, 3000.0),), (10.0, 30.0))
TEST_IN_RANGE = Condition("in_range", ((1200.0, 3000.0),), (10.0, 30.0))
TEST_LOW_SNR = Condition("low_snr", ((1200.0, 3000.0),), (0.0, 10.0))
TEST_SPEED_OUT = Condition("speed_out_of_range", ((600.0, 1200.0), (3000.0, 3600.0)), (10.0, 30.0))
TEST_CONDITIONS = (TEST_IN_RANGE, TEST_LOW_SNR, TEST_SPEED_OUT)


def _sample_rpm(rng: np.random.Generator, cond: Condition) -> float:
    lo, hi = cond.rpm_ranges[rng.integers(len(cond.rpm_ranges))]
    return float(rng.uniform(lo, hi))


def clean_signal(cls: int, rpm: float, rng: np.random.Generator, n: int = N_FFT) -> np.ndarray:
    """Noise-free vibration in g for one frame."""
    t = np.arange(n) / FS_HZ
    fr = rpm / 60.0
    ph = rng.uniform(0, 2 * np.pi, size=3)
    name = CLASSES[cls]
    if name == "healthy":
        a = (rng.uniform(0.20, 0.40), rng.uniform(0.02, 0.08), rng.uniform(0.0, 0.03))
    elif name == "imbalance":
        a1 = rng.uniform(0.8, 1.6)
        a = (a1, a1 * rng.uniform(0.03, 0.12), rng.uniform(0.0, 0.05))
    elif name == "misalignment":
        a1 = rng.uniform(0.3, 0.6)
        a = (a1, a1 * rng.uniform(1.2, 2.5), a1 * rng.uniform(0.4, 1.0))
    elif name == "bearing_outer_race":
        a = (rng.uniform(0.20, 0.40), rng.uniform(0.02, 0.08), rng.uniform(0.0, 0.03))
    else:  # pragma: no cover - guarded by CLASSES
        raise ValueError(cls)

    x = sum(a[k] * np.sin(2 * np.pi * (k + 1) * fr * t + ph[k]) for k in range(3))

    if name == "bearing_outer_race":
        bpfo = BPFO_ORDER * fr * rng.uniform(0.98, 1.02)
        f_res = rng.uniform(1100.0, 1600.0)
        tau = rng.uniform(0.002, 0.004)
        amp = rng.uniform(0.6, 1.2)
        period = 1.0 / bpfo
        t0 = rng.uniform(0, period)
        ring = np.zeros(n)
        while t0 < t[-1]:
            jitter = rng.normal(0.0, 0.01 * period)  # slip: impacts are not perfectly periodic
            tt = t - (t0 + jitter)
            m = tt >= 0
            ring[m] += amp * rng.uniform(0.7, 1.0) * np.exp(-tt[m] / tau) * np.sin(2 * np.pi * f_res * tt[m])
            t0 += period
        x = x + ring
    return x


def make_frame(cls: int, rpm: float, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """One int16 frame: clean signal + white noise at the given SNR + sensor gain spread."""
    x = clean_signal(cls, rpm, rng)
    rms = float(np.sqrt(np.mean(x**2)))
    noise = rng.normal(0.0, rms * 10 ** (-snr_db / 20.0), size=x.shape)
    gain = rng.uniform(0.7, 1.3)  # unit-to-unit sensor sensitivity spread
    y = (x + noise) * gain / FULL_SCALE_G * 32767.0
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def make_dataset(cond: Condition, per_class: int, seed: int):
    """Return (frames int16 [M, N], labels int [M], rpm [M], snr [M])."""
    rng = np.random.default_rng(seed)
    frames, labels, rpms, snrs = [], [], [], []
    for cls in range(len(CLASSES)):
        for _ in range(per_class):
            rpm = _sample_rpm(rng, cond)
            snr = float(rng.uniform(*cond.snr_db))
            frames.append(make_frame(cls, rpm, snr, rng))
            labels.append(cls)
            rpms.append(rpm)
            snrs.append(snr)
    return (np.stack(frames), np.asarray(labels), np.asarray(rpms), np.asarray(snrs))
