"""Integer feature pipeline - the reference that the C code must match bit for bit.

Every operation here uses np.int64 arrays holding values that also fit the
C types used in c/vibfault.c. Rules shared with the C side:

* rshift_round(x, s) = (x + 2**(s-1)) >> s, with an arithmetic (floor) shift.
* sat(x, lo, hi) clamps.
* No division, no modulo, no floating point after the tables are generated.

Pipeline per frame of N int16 samples:
  Hann window (Q15) -> radix-2 DIT complex FFT (Q15 twiddles, 1/2 scaling per
  stage, saturating int16 storage) -> power |X|^2 for bins 0..N/2-1 ->
  band energy sums (uint64 in C) -> piecewise-linear log2 in Q8 (int16).
"""
from __future__ import annotations

import numpy as np

from . import N_FFT

Q15 = 15
LOG2_FRAC_BITS = 8


def rshift_round(x, s: int):
    """Round-half-up arithmetic right shift. Works for ints and int64 arrays."""
    return (x + (1 << (s - 1))) >> s


def sat(x, lo: int, hi: int):
    return np.clip(x, lo, hi)


# ---------------------------------------------------------------- tables
def hann_q15(n: int = N_FFT) -> np.ndarray:
    k = np.arange(n)
    return np.round(32767 * 0.5 * (1 - np.cos(2 * np.pi * k / n))).astype(np.int64)


def twiddle_q15(n: int = N_FFT) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin of 2*pi*j/n for j < n/2, Q15. W^j = cos - i*sin."""
    j = np.arange(n // 2)
    c = np.round(32767 * np.cos(2 * np.pi * j / n)).astype(np.int64)
    s = np.round(32767 * np.sin(2 * np.pi * j / n)).astype(np.int64)
    return c, s


def band_edges(n: int = N_FFT) -> np.ndarray:
    """Band edges in FFT bins (start inclusive, end exclusive), DC excluded.

    16 narrow bands of 2 bins (8 Hz) cover 4-132 Hz where 1x/2x/3x of a
    1200-3000 rpm shaft live; 8 log-spaced bands cover the rest up to Nyquist.
    """
    half = n // 2
    low = list(range(1, 34, 2))                       # 1,3,...,33 -> 16 bands
    high = np.round(np.geomspace(33, half, 9)).astype(int).tolist()[1:]
    edges = np.asarray(low + high, dtype=np.int64)
    assert np.all(np.diff(edges) > 0) and edges[-1] == half
    return edges


N_FEATURES = len(band_edges()) - 1


def bit_reverse_indices(n: int = N_FFT) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


# ---------------------------------------------------------------- core ops
def fft_q15(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point FFT of real int16 frames [M, N]; returns (re, im) int64 in int16 range.

    Output equals round(FFT(x) / N) up to fixed-point error (1/2 scaling per stage).
    """
    x = np.asarray(frames, dtype=np.int64)
    m_rows, n = x.shape
    cos_t, sin_t = twiddle_q15(n)
    rev = bit_reverse_indices(n)
    re = x[:, rev].copy()
    im = np.zeros_like(re)
    size = 2
    while size <= n:
        half = size // 2
        step = n // size
        groups = np.arange(0, n, size)
        k = np.arange(half)
        ia = (groups[:, None] + k[None, :]).ravel()
        ib = ia + half
        tw = np.tile(k * step, len(groups))
        c = cos_t[tw]
        s = sin_t[tw]
        b_re, b_im = re[:, ib], im[:, ib]
        a_re, a_im = re[:, ia], im[:, ia]
        # t = b * (cos - i sin)
        t_re = rshift_round(b_re * c + b_im * s, Q15)
        t_im = rshift_round(b_im * c - b_re * s, Q15)
        re[:, ia] = sat(rshift_round(a_re + t_re, 1), -32768, 32767)
        im[:, ia] = sat(rshift_round(a_im + t_im, 1), -32768, 32767)
        re[:, ib] = sat(rshift_round(a_re - t_re, 1), -32768, 32767)
        im[:, ib] = sat(rshift_round(a_im - t_im, 1), -32768, 32767)
        size *= 2
    return re, im


def window_q15(frames: np.ndarray) -> np.ndarray:
    x = np.asarray(frames, dtype=np.int64)
    return sat(rshift_round(x * hann_q15(x.shape[1])[None, :], Q15), -32768, 32767)


def log2_q8(v: np.ndarray) -> np.ndarray:
    """Piecewise-linear log2 in Q8 for non-negative integers < 2**63; log2_q8(0) = 0.

    e = floor(log2 v); frac = the 8 bits after the leading one; result = 256*e + frac.
    """
    v = np.asarray(v, dtype=np.int64)
    out = np.zeros(v.shape, dtype=np.int64)
    nz = v > 0
    vv = v[nz]
    e = np.zeros(vv.shape, dtype=np.int64)
    tmp = vv.copy()
    for shift in (32, 16, 8, 4, 2, 1):  # integer floor(log2) by binary search
        big = tmp >= (np.int64(1) << shift)
        e[big] += shift
        tmp[big] >>= shift
    frac = np.where(e >= LOG2_FRAC_BITS, vv >> np.maximum(e - LOG2_FRAC_BITS, 0),
                    vv << np.maximum(LOG2_FRAC_BITS - e, 0)) & 0xFF
    out[nz] = (e << LOG2_FRAC_BITS) + frac
    return out


def features(frames: np.ndarray) -> np.ndarray:
    """int16 frames [M, N] -> log2 band energies [M, N_FEATURES] (Q8, int64 holding int16 values)."""
    frames = np.atleast_2d(frames)
    re, im = fft_q15(window_q15(frames))
    half = frames.shape[1] // 2
    power = re[:, :half] ** 2 + im[:, :half] ** 2          # fits uint32
    edges = band_edges(frames.shape[1])
    csum = np.concatenate([np.zeros((power.shape[0], 1), np.int64), np.cumsum(power, axis=1)], axis=1)
    energy = csum[:, edges[1:]] - csum[:, edges[:-1]]        # fits uint64
    return log2_q8(energy)
