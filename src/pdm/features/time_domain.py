"""Time-domain features. The rest of the set is added in M4."""

import numpy as np


def rms(signal: np.ndarray) -> np.ndarray:
    """Root mean square along the last axis: overall vibration level."""
    return np.sqrt(np.mean(np.square(signal), axis=-1))


def kurtosis(signal: np.ndarray) -> np.ndarray:
    """Kurtosis along the last axis: how spiky the signal is.

    Not "excess" kurtosis, so this matches MATLAB: 1.5 for a sine, 3 for Gaussian noise, and higher
    for a signal with sharp impacts.
    """
    centred = signal - np.mean(signal, axis=-1, keepdims=True)
    variance = np.mean(centred**2, axis=-1)
    return np.mean(centred**4, axis=-1) / variance**2
