"""Filters."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(
    signal: np.ndarray, fs: float, band_hz: tuple[float, float], order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-pass.

    Second-order sections stay numerically stable for narrow or low bands, where a single transfer
    function can blow up. Filtering forwards and backwards cancels the delay, so impacts stay at
    their true times; it also doubles the effective order.

    Args:
        signal: Samples along the last axis.
        fs: Sampling rate in Hz.
        band_hz: Lower and upper cut-off in Hz.
        order: Order of one filter pass.

    Returns:
        The filtered signal, same shape as the input.
    """
    sos = butter(order, band_hz, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=-1)
