import numpy as np
import pytest

from vibfault import N_FFT
from vibfault.fixedpoint import (band_edges, bit_reverse_indices, features, fft_q15, log2_q8,
                                 rshift_round, twiddle_q15)


def test_rshift_round_is_half_up_with_floor_shift():
    vals = np.array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    assert rshift_round(vals, 1).tolist() == [-2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3]
    assert rshift_round(-3, 1) == -1  # python ints follow the same rule


def test_bit_reverse_is_a_permutation_and_an_involution():
    rev = bit_reverse_indices(N_FFT)
    assert sorted(rev.tolist()) == list(range(N_FFT))
    assert np.array_equal(rev[rev], np.arange(N_FFT))


def test_twiddles_are_q15_and_bounded():
    c, s = twiddle_q15(N_FFT)
    assert c[0] == 32767 and s[0] == 0
    assert c[N_FFT // 4] == 0 and s[N_FFT // 4] == 32767
    assert np.max(np.abs(c)) <= 32767 and np.max(np.abs(s)) <= 32767


def test_fft_matches_float_fft_scaled_by_1_over_n():
    rng = np.random.default_rng(7)
    x = rng.integers(-20000, 20000, size=(16, N_FFT))
    re, im = fft_q15(x)
    ref = np.fft.fft(x, axis=1) / N_FFT
    err = np.max(np.abs((re + 1j * im) - ref))
    # Q15 twiddles (1.0 -> 32767) and half-up rounding in 10 stages leave a few LSB of error
    assert err < 6.0, err
    assert np.mean(np.abs((re + 1j * im) - ref)) < 1.5


def test_single_tone_lands_in_its_bin():
    n = np.arange(N_FFT)
    x = np.round(16000 * np.cos(2 * np.pi * 37 * n / N_FFT)).astype(np.int64)[None, :]
    re, im = fft_q15(x)
    mag = np.hypot(re[0], im[0])
    assert np.argmax(mag[: N_FFT // 2]) == 37
    assert abs(mag[37] - 8000) <= 2
    assert np.max(np.delete(mag[: N_FFT // 2], 37)) <= 2


def test_full_scale_inputs_saturate_instead_of_wrapping():
    alt = np.where(np.arange(N_FFT) % 2 == 0, 32767, -32768)[None, :]
    dc = np.full((1, N_FFT), -32768)
    for x in (alt, dc):
        re, im = fft_q15(x)
        ref = np.fft.fft(x, axis=1) / N_FFT
        assert np.max(np.abs((re + 1j * im) - ref)) <= 12.0  # < 0.04 % of full scale
        assert re.min() >= -32768 and re.max() <= 32767


@pytest.mark.parametrize("v,expected", [(0, 0), (1, 0), (2, 256), (3, 256 + 128), (255, 7 * 256 + 254),
                                        (256, 8 * 256), (257, 8 * 256 + 1), (511, 8 * 256 + 255), (2**40 + 2**39, 40 * 256 + 128),
                                        (2**62, 62 * 256)])
def test_log2_q8_known_values(v, expected):
    assert int(log2_q8(np.array([v]))[0]) == expected


def test_log2_q8_is_monotonic_and_close_to_log2():
    rng = np.random.default_rng(3)
    v = np.sort(rng.integers(1, 2**60, size=5000, dtype=np.int64))
    q = log2_q8(v)
    assert np.all(np.diff(q) >= 0)
    assert np.max(np.abs(q / 256.0 - np.log2(v))) < 0.09  # piecewise-linear log2 error bound


def test_band_edges_are_contiguous_and_exclude_dc():
    e = band_edges(N_FFT)
    assert e[0] == 1 and e[-1] == N_FFT // 2
    assert np.all(np.diff(e) >= 2)


def test_features_shape_and_range():
    rng = np.random.default_rng(0)
    x = rng.integers(-32768, 32768, size=(5, N_FFT))
    f = features(x)
    assert f.shape == (5, len(band_edges()) - 1)
    assert f.min() >= 0 and f.max() <= 16383


def test_silence_gives_zero_features():
    assert np.all(features(np.zeros((1, N_FFT), dtype=np.int16)) == 0)
