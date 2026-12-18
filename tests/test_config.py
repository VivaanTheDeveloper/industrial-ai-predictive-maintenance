import pytest
import yaml
from pydantic import ValidationError

from pdm.config import DEFAULT_CONFIG_PATH, Config, load_config


@pytest.fixture
def raw() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_default_config_matches_agreed_protocol():
    config = load_config()
    assert config.signal.fs_hz == 12_000
    assert config.segmentation.window_samples == 2048
    assert config.splits.test_load_hp == 3
    assert config.splits.train_loads_hp == (0, 1, 2)
    assert 0.028 not in config.dataset.fault_sizes_in


def test_bearing_ratios_are_physically_consistent():
    # For N balls, BPFI + BPFO = N and BPFO = N * FTF. The 6205 has 9 balls.
    bearing = load_config().bearing
    assert bearing.bpfi + bearing.bpfo == pytest.approx(9, abs=1e-3)
    assert bearing.bpfo == pytest.approx(9 * bearing.ftf, abs=1e-3)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("segmentation", "eval_overlap", 0.5),
        ("segmentation", "train_overlap", 1.0),
        ("segmentation", "windw_samples", 1024),
        ("envelope", "band_hz", [5000, 1000]),
        ("envelope", "band_hz", [1000, 6000]),
        ("splits", "test_load_hp", 7),
        ("signal", "lowpass_stop_hz", 4000),
        ("features", "band_edges_hz", [0, 2000, 1000]),
        ("features", "band_edges_hz", [0, 6000]),
    ],
)
def test_invalid_values_are_rejected(raw, section, key, value):
    raw[section][key] = value
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_config_is_read_only():
    with pytest.raises(ValidationError):
        load_config().seed = 1
