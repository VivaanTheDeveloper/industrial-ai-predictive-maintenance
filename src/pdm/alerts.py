"""Turn fault probabilities into a maintenance state: normal, watch or alarm.

One odd window should not call out a technician. Two ideas prevent that:

* Persistence: an alarm needs several high windows among the most recent ones. This costs time,
  because the first high window is never enough on its own.
* Hysteresis: the level that clears a warning is well below the level that starts one, and must hold
  for several windows. Otherwise a probability hovering near one limit would switch the state on and
  off.
"""

from collections import deque
from collections.abc import Iterable
from enum import StrEnum

from pdm.config import AlertsConfig


class State(StrEnum):
    """Maintenance state. These are not ISO 10816/20816 zones, which need velocity in mm/s."""

    NORMAL = "normal"
    WATCH = "watch"
    ALARM = "alarm"


class AlertTracker:
    """Follows one machine, one window at a time."""

    def __init__(self, settings: AlertsConfig) -> None:
        """Start in the normal state."""
        self.settings = settings
        self.state = State.NORMAL
        self._recent: deque[float] = deque(maxlen=settings.history_windows)
        self._quiet = 0

    def update(self, p_fault: float) -> State:
        """Add the next window and return the new state.

        Args:
            p_fault: 1 - P(normal) for the window.
        """
        settings = self.settings
        self._recent.append(p_fault)
        self._quiet = self._quiet + 1 if p_fault < settings.clear_below else 0
        high = sum(p >= settings.alarm_at for p in self._recent)

        if self.state is not State.ALARM and high >= settings.alarm_windows:
            self.state = State.ALARM
        elif self.state is not State.NORMAL and self._quiet >= settings.clear_windows:
            self.state = State.NORMAL
            # Forget the old fault, or its windows could raise a second alarm straight away.
            self._recent.clear()
        elif self.state is State.NORMAL and p_fault >= settings.watch_at:
            self.state = State.WATCH
        return self.state


def track(p_faults: Iterable[float], settings: AlertsConfig) -> list[State]:
    """State after each window of a sequence."""
    tracker = AlertTracker(settings)
    return [tracker.update(p) for p in p_faults]
