"""Make every signal comparable before any model sees it.

Normal recordings were made at 48 kHz and fault recordings at 12 kHz, with different equipment
settings. Two traces of that remain after resampling, and either would let a model recognise
"normal" without looking at the bearing:

* fault files fade out above about 5.4 kHz, but resampled Normal files do not;
* Normal files have a larger constant sensor offset than most fault files.

So the same steps are applied to everything, including signals sent to the API: resample, low-pass
below the point where the files differ, and remove the offset.
"""

from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord

from pdm.config import SignalConfig
from pdm.data.resample import resample_to


@lru_cache
def _lowpass_taps(fs: int, pass_hz: float, stop_hz: float, attenuation_db: float) -> np.ndarray:
    """Design a linear-phase FIR low-pass that reaches ``attenuation_db`` at ``stop_hz``."""
    n_taps, beta = kaiserord(attenuation_db, (stop_hz - pass_hz) / (fs / 2))
    return firwin(n_taps | 1, (pass_hz + stop_hz) / 2, window=("kaiser", beta), fs=fs)


def condition(signal: np.ndarray, fs_in: int, settings: SignalConfig) -> np.ndarray:
    """Resample to the common rate, low-pass, and remove the constant offset.

    An odd-length symmetric FIR filter with centred output adds no delay, so impacts stay at their
    true times.

    Args:
        signal: One recording (1-D) at its original rate.
        fs_in: Original rate in Hz.
        settings: Common rate and low-pass edges.

    Returns:
        The conditioned signal at ``settings.fs_hz``.
    """
    resampled = resample_to(signal, fs_in, settings.fs_hz)
    centred = resampled - resampled.mean()
    taps = _lowpass_taps(settings.fs_hz, settings.lowpass_pass_hz, settings.lowpass_stop_hz, 80.0)
    return fftconvolve(centred, taps, mode="same")
