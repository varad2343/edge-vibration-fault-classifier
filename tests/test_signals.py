import numpy as np

from vibfault import CLASSES, FS_HZ, N_FFT
from vibfault.signals import TEST_SPEED_OUT, TRAIN, make_dataset, make_frame


def _amp_at(frame, f_hz):
    spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
    k = int(round(f_hz * len(frame) / FS_HZ))
    return spec[max(k - 1, 0):k + 2].max()


def test_dataset_is_deterministic_and_int16():
    a = make_dataset(TRAIN, 3, seed=5)
    b = make_dataset(TRAIN, 3, seed=5)
    assert a[0].dtype == np.int16 and a[0].shape == (12, N_FFT)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.bincount(a[1]).tolist() == [3] * len(CLASSES)


def test_different_seeds_give_different_frames():
    a = make_dataset(TRAIN, 5, seed=1)[0]
    b = make_dataset(TRAIN, 5, seed=2)[0]
    assert not any(np.array_equal(x, y) for x in a for y in b)


def test_speed_out_of_range_split_really_is_out_of_range():
    _, _, rpm, _ = make_dataset(TEST_SPEED_OUT, 50, seed=9)
    assert np.all((rpm < 1200) | (rpm > 3000))


def _median_ratio(cls, num_order, den_order, n=40):
    rng = np.random.default_rng(11)
    out = []
    for _ in range(n):
        rpm = rng.uniform(1500, 2700)
        x = make_frame(cls, rpm, 30.0, rng).astype(float)
        fr = rpm / 60
        out.append(_amp_at(x, num_order * fr) / _amp_at(x, den_order * fr))
    return float(np.median(out))


def test_imbalance_is_dominated_by_1x():
    assert _median_ratio(CLASSES.index("imbalance"), 1, 2) > 5


def test_misalignment_has_strong_2x():
    assert _median_ratio(CLASSES.index("misalignment"), 2, 1) > 1.1


def test_bearing_fault_adds_resonance_energy():
    rng = np.random.default_rng(12)

    def band_energy(cls):
        e = []
        for _ in range(30):
            x = make_frame(cls, 2000, 30.0, rng).astype(float)
            spec = np.abs(np.fft.rfft(x)) ** 2
            f = np.fft.rfftfreq(N_FFT, 1 / FS_HZ)
            e.append(spec[(f > 1000) & (f < 1700)].sum() / spec.sum())
        return np.median(e)

    assert band_energy(CLASSES.index("bearing_outer_race")) > 10 * band_energy(CLASSES.index("healthy"))
