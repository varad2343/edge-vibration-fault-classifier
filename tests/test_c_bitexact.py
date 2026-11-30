"""The C implementation must reproduce the Python integer model exactly."""
import copy

import numpy as np
import pytest

from vibfault import CLASSES, N_FFT
from vibfault.cbuild import build_host, run_host
from vibfault.export import header_text, write_header
from vibfault.fixedpoint import N_FEATURES, features
from vibfault.model import int_forward, quantise_input


def _compare(trained, host_exe, frames, work_dir):
    frames = np.asarray(frames, dtype=np.int16)
    cls, logits, feats, xq = run_host(host_exe, frames, work_dir, N_FEATURES, len(CLASSES))
    py_feats = features(frames)
    py_xq = quantise_input(py_feats, trained.qm.off, trained.qm.mul)
    py_logits, py_cls = int_forward(trained.qm, py_xq)
    np.testing.assert_array_equal(feats, py_feats, err_msg="features differ")
    np.testing.assert_array_equal(xq, py_xq, err_msg="quantised inputs differ")
    np.testing.assert_array_equal(logits, py_logits, err_msg="logits differ")
    np.testing.assert_array_equal(cls, py_cls, err_msg="class differs")


@pytest.mark.parametrize("split", ["in_range", "low_snr", "speed_out_of_range"])
def test_c_matches_python_on_every_held_out_frame(trained, host_exe, tmp_path, split):
    _compare(trained, host_exe, trained.tests[split].frames, tmp_path)


def test_c_matches_python_on_edge_case_frames(trained, host_exe, tmp_path):
    n = np.arange(N_FFT)
    rng = np.random.default_rng(42)
    frames = [
        np.zeros(N_FFT),
        np.full(N_FFT, 32767),
        np.full(N_FFT, -32768),
        np.where(n % 2 == 0, 32767, -32768),                 # Nyquist, full scale
        np.where((n // 64) % 2 == 0, 32767, -32768),         # square wave, saturates
        np.eye(1, N_FFT, 100).ravel() * -32768,               # single impulse
        rng.integers(-32768, 32768, N_FFT),                   # full-scale noise
        rng.integers(-2, 3, N_FFT),                           # near-silence
    ]
    _compare(trained, host_exe, np.stack(frames), tmp_path)


def test_header_generation_is_deterministic(trained):
    assert header_text(trained.qm) == header_text(trained.qm)


def test_c_build_uses_the_supplied_header(trained, host_exe, tmp_path):
    """Guard against the build silently picking up a different model_data.h."""
    qm = copy.deepcopy(trained.qm)
    qm.biases[-1] = qm.biases[-1].copy()
    qm.biases[-1][0] += 1000
    write_header(qm, tmp_path / "model_data.h")
    exe = build_host(tmp_path, tmp_path)
    frames = trained.tests["in_range"].frames[:20]
    _, base, _, _ = run_host(host_exe, frames, tmp_path, N_FEATURES, len(CLASSES))
    _, moved, _, _ = run_host(exe, frames, tmp_path, N_FEATURES, len(CLASSES))
    assert np.array_equal(moved[:, 0] - base[:, 0], np.full(20, 1000))
    assert np.array_equal(moved[:, 1:], base[:, 1:])
