import numpy as np
import pytest
from willie.willie_cyclo_rx import measure_cyclo, calibrate


# Fake SDR: noise with power 1, plus BPSK at an unknown carrier offset when Alice is on
class FakeSDR:
    def __init__(self, alice_db=None, n=20_000, seed=0):
        self.alice_db = alice_db
        self.n = n
        self.rng = np.random.default_rng(seed)

    def rx(self):
        noise = (self.rng.standard_normal(self.n) + 1j * self.rng.standard_normal(self.n)) / np.sqrt(2)
        if self.alice_db is None:
            return noise
        bits = np.repeat(2 * self.rng.integers(0, 2, self.n // 10) - 1, 10)
        offset = np.exp(2j * np.pi * 0.05 * np.arange(self.n))
        return noise + np.sqrt(10 ** (self.alice_db / 10)) * bits * offset


# The statistic should not depend on the noise power
def test_noise_power_does_not_matter():
    x = FakeSDR(seed=0).rx()
    assert measure_cyclo(10 * x) == pytest.approx(measure_cyclo(x))

# Alice silent, few false alarms
def test_few_false_alarms():
    sdr = FakeSDR(seed=1)
    thr = calibrate(sdr)
    assert np.mean([measure_cyclo(sdr.rx()) > thr for _ in range(200)]) < 0.05

# Alice strong (-5 dB), always detected
def test_detects_strong_bpsk():
    thr = calibrate(FakeSDR(seed=2))
    sdr = FakeSDR(alice_db=-5, seed=3)
    assert all(measure_cyclo(sdr.rx()) > thr for _ in range(20))

# Alice weak (-30 dB), almost never detected
def test_misses_weak_bpsk():
    thr = calibrate(FakeSDR(seed=4))
    sdr = FakeSDR(alice_db=-30, seed=5)
    assert np.mean([measure_cyclo(sdr.rx()) > thr for _ in range(200)]) < 0.05
