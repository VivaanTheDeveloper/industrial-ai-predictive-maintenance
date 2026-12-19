import pytest
from pydantic import ValidationError

from pdm.alerts import State, track
from pdm.config import AlertsConfig, load_config

N, W, A = State.NORMAL, State.WATCH, State.ALARM


@pytest.fixture
def settings() -> AlertsConfig:
    return load_config().alerts.model_copy(
        update={
            "clear_below": 0.2,
            "watch_at": 0.5,
            "alarm_at": 0.8,
            "alarm_windows": 3,
            "history_windows": 5,
            "clear_windows": 3,
        }
    )


@pytest.mark.parametrize(
    ("p_faults", "expected"),
    [
        ([0.1, 0.4, 0.1], [N, N, N]),
        ([0.5, 0.79, 0.79, 0.79], [W, W, W, W]),  # suspicious, but never high enough to alarm
        ([0.9, 0.9, 0.9], [W, W, A]),
        ([0.9, 0.1, 0.9, 0.1, 0.9], [W, W, W, W, A]),  # 3 of the last 5
        ([0.9, 0.3, 0.3, 0.9, 0.3, 0.9], [W, W, W, W, W, W]),  # the first one is too old to count
    ],
)
def test_persistence(settings, p_faults, expected):
    assert track(p_faults, settings) == expected


def test_one_odd_window_never_alarms(settings):
    assert track([0.0] * 5 + [1.0] + [0.0] * 5, settings) == [N] * 5 + [W] * 3 + [N] * 3


def test_hysteresis_holds_the_alarm(settings):
    # Between the clear and watch levels the state must not change.
    assert track([0.9] * 3 + [0.3] * 10, settings)[-1] is A
    # Quiet windows must be in a row.
    assert track([0.9] * 3 + [0.1, 0.1, 0.3, 0.1, 0.1], settings)[-1] is A
    assert track([0.9] * 3 + [0.1] * 3, settings)[-1] is N


def test_cleared_alarm_forgets_old_windows(settings):
    long_memory = settings.model_copy(update={"history_windows": 8})
    states = track([0.9] * 3 + [0.1] * 3 + [0.9, 0.9, 0.9], long_memory)
    assert states[-4:] == [N, W, W, A]


@pytest.mark.parametrize("change", [{"clear_below": 0.6}, {"alarm_windows": 9}, {"alarm_at": 1.5}])
def test_impossible_settings_are_refused(settings, change):
    with pytest.raises(ValidationError):
        AlertsConfig.model_validate(settings.model_dump() | change)
