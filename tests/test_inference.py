import subprocess
import sys

import numpy as np
import pytest
from conftest import FS, RATIOS, RPM, SIZE, make_signal

from pdm.alert_study import KNOCK_SIZES, knocked, measure
from pdm.alerts import State
from pdm.benchmark import time_calls
from pdm.config import load_config
from pdm.inference import Diagnoser, SignalError


@pytest.fixture(scope="module")
def diagnoser(model_dir):
    return Diagnoser(model_dir)


@pytest.mark.parametrize("label", [name for name in RATIOS if name != "normal"])
def test_fault_raises_alarm_with_evidence(diagnoser, label):
    result = diagnoser.diagnose(make_signal(label, seed=9), FS, RPM)
    assert result.alert.state is State.ALARM
    assert result.alert.fault_type == label
    assert "times the background" in result.alert.evidence
    assert result.alert.action == diagnoser.config.alerts.actions[label]
    strongest = max(result.evidence, key=lambda item: item.strength)
    assert strongest.ratio == pytest.approx(1, abs=0.01)


def test_healthy_signal(diagnoser):
    result = diagnoser.diagnose(make_signal("normal", seed=9), FS, RPM)
    assert result.alert.state is State.NORMAL
    assert result.alert.fault_type is None
    assert len(result.windows) == 4 * FS // SIZE
    assert sum(result.windows[0].probabilities.values()) == pytest.approx(1)
    assert result.notes == []


def test_fault_is_judged_from_when_it_started(diagnoser):
    signal = np.concatenate([make_signal("normal", 8, 8.0), make_signal("inner_race", 9)])
    alone = diagnoser.diagnose(make_signal("inner_race", 9), FS, RPM)
    result = diagnoser.diagnose(signal, FS, RPM)
    assert result.windows[0].state is State.NORMAL
    assert result.alert.fault_type == "inner_race"
    assert result.alert.confidence == pytest.approx(alone.alert.confidence, abs=0.05)


def test_missing_peak_is_admitted(diagnoser):
    strict = diagnoser.config.alerts.model_copy(update={"min_evidence": 1e6})
    config = diagnoser.config.model_copy(update={"alerts": strict})
    picky = Diagnoser.__new__(Diagnoser)
    picky.__dict__ = diagnoser.__dict__ | {"config": config}
    alert = picky.diagnose(make_signal("ball"), FS, RPM).alert
    assert alert.evidence.startswith("No clear envelope peak")


def test_other_rate_and_speed_are_noted(diagnoser):
    result = diagnoser.diagnose(make_signal("inner_race", fs=48_000), 48_000, RPM)
    assert result.alert.fault_type == "inner_race"
    assert "Resampled from 48000" in result.notes[0]
    assert "untested" in diagnoser.diagnose(make_signal("normal"), FS, 3000).notes[0]


def test_model_settings_win_over_the_config_file(model_dir):
    config = load_config()
    assert config.segmentation.window_samples != SIZE
    assert Diagnoser(model_dir, config).config.segmentation.window_samples == SIZE


@pytest.mark.parametrize(
    ("signal", "fs", "rpm", "message"),
    [
        (np.ones((2, SIZE)), FS, RPM, "single channel"),
        (np.full(SIZE, np.nan), FS, RPM, "NaN"),
        (np.ones(SIZE - 1), FS, RPM, "too short"),
        (np.ones(SIZE), 48_000, RPM, "too short"),
        (np.ones(SIZE), FS, RPM, "flat"),
        (np.ones(SIZE), 8_000, RPM, "fs must be"),
        (np.ones(SIZE), FS, 10, "rpm must be"),
        (np.ones(2_000_001), FS, RPM, "longer than"),
    ],
)
def test_bad_signals_are_refused(diagnoser, signal, fs, rpm, message):
    with pytest.raises(SignalError, match=message):
        diagnoser.diagnose(signal, fs, rpm)


@pytest.mark.parametrize("level", [0.0, 0.3])
def test_dead_sensor_is_not_called_healthy(diagnoser, level):
    signal = np.concatenate([make_signal("normal"), np.full(SIZE, level)])
    with pytest.raises(SignalError, match="flat"):
        diagnoser.diagnose(signal, FS, RPM)


def test_study_measures_delay_and_false_alarms():
    alerts = load_config().alerts
    quiet = np.zeros(6)
    run = {
        "split": "a",
        "healthy": quiet,
        "knock": {size: np.ones(6) for size in KNOCK_SIZES},
        "faulty": np.ones(5),
    }
    three = measure([run], alerts, 0.5)
    assert three["delay_median_s"] == alerts.alarm_windows * 0.5
    assert three["healthy_recordings_with_alarm"] == 0
    assert three["alarms_per_30x_knock"] == 0
    one = measure([run], alerts.model_copy(update={"alarm_windows": 1}), 0.5)
    assert one["alarms_per_30x_knock"] == 1
    assert measure([run | {"faulty": quiet}], alerts, 0.5)["missed_runs"] == 1


def test_knock_is_added_once():
    windows = np.random.default_rng(0).normal(size=(2, SIZE))
    changed = knocked(windows, FS, 10) != windows
    assert 0 < changed.sum(axis=1).max() <= 0.01 * FS


def test_time_calls():
    calls = []
    result = time_calls(lambda: calls.append(1), repeats=10)
    assert len(calls) == 30
    assert 0 <= result["p50_ms"] <= result["p95_ms"]


def test_inference_does_not_need_pytorch(model_dir):
    """The API image should stay small, so serving must not import training code."""
    code = (
        "import sys; from pathlib import Path; from pdm.inference import Diagnoser; "
        f"Diagnoser(Path({str(model_dir)!r})); sys.exit('torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
