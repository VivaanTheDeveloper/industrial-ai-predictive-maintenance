"""Bring signals to the common sampling rate."""

from math import gcd

import numpy as np
from scipy.signal import resample_poly


def resample_to(signal: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Resample with an anti-aliasing filter.

    Keeping every 4th sample of a 48 kHz signal would fold content above 6 kHz back into the band
    we analyse. ``resample_poly`` low-pass filters first, so that content is removed instead.

    Args:
        signal: 1-D signal sampled at ``fs_in``.
        fs_in: Original rate in Hz.
        fs_out: Target rate in Hz.

    Returns:
        The signal at ``fs_out``; an unchanged copy if the rates match.
    """
    if fs_in == fs_out:
        return signal.copy()
    divisor = gcd(fs_in, fs_out)
    return resample_poly(signal, fs_out // divisor, fs_in // divisor)
