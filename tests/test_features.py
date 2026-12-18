import numpy as np
import pytest

from pdm import synthetic
from pdm.features.time_domain import kurtosis, rms


def test_sine_has_textbook_rms_and_kurtosis():
    sine = 0.2 * np.sin(2 * np.pi * 30 * np.arange(40_000) / 20_000)
    assert rms(sine) == pytest.approx(0.2 / np.sqrt(2))
    assert kurtosis(sine) == pytest.approx(1.5)


def test_gaussian_noise_has_kurtosis_three():
    noise = np.random.default_rng(0).normal(size=1_000_000)
    assert kurtosis(noise) == pytest.approx(3, abs=0.02)


@pytest.mark.parametrize(
    ("name", "expected_rms", "expected_kurtosis"),
    # First two follow from theory: sine of amplitude A plus noise sigma. The bearing values are
    # the ones stated in the original report.
    [("healthy", 0.150, 1.81), ("unbalance", 0.427, 1.54), ("bearing_fault", 0.102, 4.87)],
)
def test_synthetic_conditions(name, expected_rms, expected_kurtosis):
    signal = synthetic.CONDITIONS[name](np.random.default_rng(0))
    assert rms(signal) == pytest.approx(expected_rms, abs=0.001)
    assert kurtosis(signal) == pytest.approx(expected_kurtosis, rel=0.03)
