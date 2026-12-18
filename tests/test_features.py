import numpy as np
import pytest

from pdm import synthetic
from pdm.config import load_config
from pdm.features.envelope_features import defect_strengths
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


@pytest.mark.parametrize(("tolerance", "bpfi_h3_is_clean"), [(0.005, True), (0.02, False)])
def test_defect_strength_points_at_the_simulated_outer_race_fault(tolerance, bpfi_h3_is_clean):
    config = load_config()
    # The simulated machine has BPFO at 120 Hz with a 30 Hz shaft, so a ratio of 4.
    bearing = config.bearing.model_copy(update={"bpfo": 4.0})
    settings = config.envelope.model_copy(update={"tolerance": tolerance})
    generate = synthetic.CONDITIONS
    faulty, healthy = (
        defect_strengths(
            generate[name](np.random.default_rng(0)),
            synthetic.FS_HZ,
            1800,
            bearing,
            settings,
        )
        for name in ("bearing_fault", "healthy")
    )
    assert len(faulty) == 12
    assert faulty["bpfo_h1"] > 50
    # 3 x BPFI (487 Hz) is 1.6% from 4 x BPFO (480 Hz). A wide search band picks up the wrong peak.
    assert (faulty["bpfi_h3"] < 10) == bpfi_h3_is_clean
    others = [v for k, v in faulty.items() if not k.startswith("bpfo") and k != "bpfi_h3"]
    assert max(others) < 10
    assert max(healthy.values()) < 10


def test_defect_strength_works_when_bins_are_wider_than_the_tolerance():
    config = load_config()
    window = np.random.default_rng(0).normal(size=config.segmentation.window_samples)
    strengths = defect_strengths(window, 12_000, 1750, config.bearing, config.envelope)
    assert np.isfinite(list(strengths.values())).all()


def test_defect_strength_ignores_overall_level():
    config = load_config()
    window = np.random.default_rng(0).normal(size=4096)
    quiet, loud = (
        defect_strengths(gain * window, 12_000, 1750, config.bearing, config.envelope)
        for gain in (1, 100)
    )
    assert quiet == pytest.approx(loud)
