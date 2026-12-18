import numpy as np
import pytest

from pdm.segment import extract_windows, window_starts


def test_window_counts():
    assert window_starts(10_000, 2048, 0.0).tolist() == [0, 2048, 4096, 6144]
    assert window_starts(10_000, 2048, 0.5).size == 8
    assert window_starts(2048, 2048, 0.5).tolist() == [0]
    assert window_starts(2047, 2048, 0.0).size == 0


@pytest.mark.parametrize("overlap", [0.0, 0.5, 0.75])
def test_neighbours_share_exactly_the_requested_fraction(overlap):
    assert set(np.diff(window_starts(50_000, 2048, overlap))) == {2048 * (1 - overlap)}


def test_windows_hold_the_right_samples():
    windows = extract_windows(np.arange(100), np.array([0, 10, 60]), 40)
    assert windows.shape == (3, 40)
    assert windows[:, 0].tolist() == [0, 10, 60]
    assert windows[2, -1] == 99
