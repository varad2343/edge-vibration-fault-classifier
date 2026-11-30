import numpy as np
import pytest

from vibfault.model import IN_SHIFT, int_forward, quantise_input, quantise_multiplier


@pytest.mark.parametrize("real", [0.5, 0.123456, 1e-3, 3.7e-6, 0.999999])
def test_quantised_multiplier_is_accurate(real):
    m, sh = quantise_multiplier(real)
    assert 2**30 <= m < 2**31
    assert abs(m / 2**sh - real) / real < 1e-9


def test_input_quantiser_never_overflows(trained):
    qm = trained.qm
    extremes = np.array([[0] * len(qm.off), [16383] * len(qm.off)])
    q = quantise_input(extremes, qm.off, qm.mul)
    assert q.min() >= -128 and q.max() <= 127
    assert np.max(np.abs((extremes - qm.off) * qm.mul)) + (1 << (IN_SHIFT - 1)) < 2**31


def test_weights_and_biases_fit_their_c_types(trained):
    for w, b in zip(trained.qm.weights, trained.qm.biases):
        assert w.min() >= -127 and w.max() <= 127
        assert np.max(np.abs(b)) < 2**31


def test_in_range_accuracy(metrics):
    m = metrics["in_range"]
    assert m["acc_int8"] >= 0.95, m
    assert m["acc_float"] >= 0.95, m


@pytest.mark.parametrize("split", ["in_range", "low_snr", "speed_out_of_range"])
def test_int8_agrees_with_float_model(metrics, split):
    assert metrics[split]["float_int8_agreement"] >= 0.98, metrics[split]


def test_int8_accuracy_drop_is_small(metrics):
    for name, m in metrics.items():
        assert m["acc_int8"] >= m["acc_float"] - 0.02, (name, m)


def test_harder_splits_do_not_collapse(metrics):
    # regression guards with margin below the measured values (see README)
    assert metrics["low_snr"]["acc_int8"] >= 0.70
    assert metrics["speed_out_of_range"]["acc_int8"] >= 0.60


def test_int_forward_is_deterministic(trained):
    s = trained.tests["in_range"]
    a = int_forward(trained.qm, s.x_q)
    b = int_forward(trained.qm, s.x_q.copy())
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
