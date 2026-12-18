import numpy as np
import pandas as pd
import pytest

from pdm import synthetic
from pdm.config import load_config
from pdm.features.build import (
    METADATA,
    compute_features,
    feature_names,
    recording_table,
    ten_class_label,
)
from pdm.features.envelope_features import defect_strengths
from pdm.features.freq_domain import freq_features
from pdm.features.time_domain import kurtosis, rms, time_features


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
    assert len(faulty) == 11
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


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def recording_row() -> pd.Series:
    return pd.Series(
        {
            "file_id": 7,
            "label": "outer_race",
            "fault_size_in": 0.007,
            "or_position": 6,
            "load_hp": 1,
            "rpm": 1800,
        }
    )


def test_feature_table_has_stable_columns_and_no_nans(config, recording_row):
    signal = synthetic.bearing_fault(np.random.default_rng(0), fs=12_000)
    table = recording_table(signal, recording_row, config)
    names = feature_names(table)
    assert len(names) == 32
    assert names[0] == "rms"
    assert names[-1] == "bsf2_h3"
    assert np.isfinite(table[names].to_numpy(dtype=float)).all()
    assert list(table.columns[: len(METADATA)]) == METADATA
    assert set(table["label10"]) == {"outer_race_007"}


def test_evaluation_windows_do_not_overlap(config, recording_row):
    signal = synthetic.healthy(np.random.default_rng(0), fs=12_000)
    table = recording_table(signal, recording_row, config)
    starts = table.loc[table["use_for_evaluation"], "start_idx"]
    assert (np.diff(starts) >= config.segmentation.window_samples).all()
    assert table["use_for_training"].sum() > len(starts)


def test_features_do_not_depend_on_the_rest_of_the_batch(config):
    windows = np.random.default_rng(0).normal(size=(5, 2048))
    together = compute_features(windows, 1750, config)
    alone = compute_features(windows[2:3], 1750, config)
    np.testing.assert_allclose(together.iloc[2], alone.iloc[0])


def test_only_level_features_change_with_gain(config):
    windows = np.random.default_rng(0).normal(size=(2, 2048))
    ratio = (
        compute_features(3 * windows, 1750, config) / compute_features(windows, 1750, config)
    ).mean()
    changed = set(ratio.index[~np.isclose(ratio, 1)])
    assert changed == {"rms", "peak", "peak_to_peak", "shaft_1x", "shaft_2x", "shaft_3x"}
    assert ratio[list(changed)].to_numpy() == pytest.approx(3)


def test_time_factors_match_theory_for_a_sine():
    sine = 2 * np.sin(2 * np.pi * 10 * np.arange(12_000) / 12_000)[None]
    features = {k: float(v[0]) for k, v in time_features(sine).items()}
    assert features["peak_to_peak"] == pytest.approx(4, rel=1e-3)
    assert features["crest_factor"] == pytest.approx(np.sqrt(2), rel=1e-3)
    assert features["shape_factor"] == pytest.approx(np.pi / (2 * np.sqrt(2)), rel=1e-3)
    assert features["impulse_factor"] == pytest.approx(np.pi / 2, rel=1e-3)
    assert features["skewness"] == pytest.approx(0, abs=1e-9)


def test_frequency_features_locate_a_tone(config):
    t = np.arange(12_000) / 12_000
    tone = np.sin(2 * np.pi * 2500 * t) + 0.3 * np.sin(2 * np.pi * 30 * t)
    features = freq_features(tone[None], 12_000, 1800, config.features.band_edges_hz)
    values = {k: float(v[0]) for k, v in features.items()}
    assert values["shaft_1x"] == pytest.approx(0.3, rel=0.01)
    assert values["shaft_2x"] < 1e-3
    assert values["band_2000_3000"] == pytest.approx(1 / 1.09, rel=0.01)
    assert sum(v for k, v in values.items() if k.startswith("band_")) == pytest.approx(1)


def test_ten_class_labels(recording_row):
    assert ten_class_label(recording_row) == "outer_race_007"
    assert ten_class_label(recording_row.replace({6: 3})) == ""
    assert ten_class_label(pd.Series({"label": "normal"})) == "normal"
