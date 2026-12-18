"""Cut recordings into fixed-length windows."""

import numpy as np


def window_starts(n_samples: int, size: int, overlap: float) -> np.ndarray:
    """First sample of each full window. Leftover samples at the end are dropped.

    Args:
        n_samples: Length of the recording.
        size: Window length.
        overlap: Fraction shared by neighbouring windows, from 0 up to but not including 1.

    Returns:
        Start indices; empty if the recording is shorter than one window.
    """
    step = max(1, round(size * (1 - overlap)))
    return np.arange(0, n_samples - size + 1, step)


def extract_windows(signal: np.ndarray, starts: np.ndarray, size: int) -> np.ndarray:
    """Return the windows beginning at ``starts`` as an array of shape (n_windows, size)."""
    return np.lib.stride_tricks.sliding_window_view(signal, size)[starts]
