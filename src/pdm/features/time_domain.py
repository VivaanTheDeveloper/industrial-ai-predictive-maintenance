"""Time-domain features: how strong and how spiky the vibration is.

Mean and standard deviation are left out on purpose. The mean is a constant sensor offset that
differs between Normal and fault files, and with it removed the standard deviation equals the RMS.
"""

import numpy as np


def rms(signal: np.ndarray) -> np.ndarray:
    """Root mean square along the last axis: overall vibration level."""
    return np.sqrt(np.mean(np.square(signal), axis=-1))


def _standardised_moment(signal: np.ndarray, order: int) -> np.ndarray:
    centred = signal - np.mean(signal, axis=-1, keepdims=True)
    variance = np.mean(centred**2, axis=-1)
    return np.mean(centred**order, axis=-1) / variance ** (order / 2)


def skewness(signal: np.ndarray) -> np.ndarray:
    """Asymmetry along the last axis: 0 when peaks and troughs are alike."""
    return _standardised_moment(signal, 3)


def kurtosis(signal: np.ndarray) -> np.ndarray:
    """Kurtosis along the last axis: how spiky the signal is.

    Not "excess" kurtosis, so this matches MATLAB: 1.5 for a sine, 3 for Gaussian noise, and higher
    for a signal with sharp impacts.
    """
    return _standardised_moment(signal, 4)


def time_features(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Compute all time-domain features.

    The factors are ratios, so they describe the shape of the signal and ignore its level. They
    differ in how strongly one sharp peak moves them.

    Args:
        windows: Shape (n_windows, size).

    Returns:
        Feature name to array of length n_windows.
    """
    magnitude = np.abs(windows)
    peak = magnitude.max(axis=-1)
    mean_abs = magnitude.mean(axis=-1)
    level = rms(windows)
    return {
        "rms": level,
        "peak": peak,
        "peak_to_peak": np.ptp(windows, axis=-1),
        "kurtosis": kurtosis(windows),
        "skewness": skewness(windows),
        "crest_factor": peak / level,
        "shape_factor": level / mean_abs,
        "impulse_factor": peak / mean_abs,
        "clearance_factor": peak / np.sqrt(magnitude).mean(axis=-1) ** 2,
    }
