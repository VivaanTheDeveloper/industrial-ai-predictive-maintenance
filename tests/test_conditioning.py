import numpy as np
import pytest

from pdm.config import load_config
from pdm.dsp.conditioning import condition
from pdm.shortcuts import top_band_share

SETTINGS = load_config().signal


def tone(freq: float, fs: int = 12_000, seconds: int = 2) -> np.ndarray:
    return np.sin(2 * np.pi * freq * np.arange(fs * seconds) / fs)


@pytest.mark.parametrize("freq", [30, 1000, 5000])
def test_useful_band_is_unchanged_and_not_delayed(freq):
    signal = tone(freq)
    middle = slice(500, -500)
    np.testing.assert_allclose(
        condition(signal, 12_000, SETTINGS)[middle], signal[middle], atol=2e-3
    )


def test_rolloff_region_and_offset_are_removed():
    cleaned = condition(tone(5500) + 0.0125, 12_000, SETTINGS)
    assert np.abs(cleaned[500:-500]).max() < 2e-4


def test_recordings_at_different_rates_end_up_with_the_same_filter_shape():
    rng = np.random.default_rng(0)
    for fs in (12_000, 48_000):
        cleaned = condition(rng.normal(size=10 * fs), fs, SETTINGS)
        assert cleaned.size == 120_000
        assert top_band_share(cleaned, 12_000, SETTINGS.lowpass_stop_hz) < 1e-7
