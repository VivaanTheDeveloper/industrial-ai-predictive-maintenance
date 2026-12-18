"""Frequency spectra."""

import numpy as np
from scipy.signal import welch


def amplitude_spectrum(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided FFT amplitude spectrum.

    Scaled so that a sine of amplitude A shows a peak of height A. The original MATLAB plots used
    the two-sided scale, which shows A/2. Frequency resolution is ``fs / n_samples``.

    Args:
        signal: Samples along the last axis.
        fs: Sampling rate in Hz.

    Returns:
        Frequencies in Hz, and amplitudes in the units of the signal.
    """
    n = signal.shape[-1]
    amplitude = np.abs(np.fft.rfft(signal, axis=-1)) / n
    # Fold negative frequencies onto positive ones. DC and Nyquist have no mirror image.
    amplitude[..., 1 : None if n % 2 else -1] *= 2
    return np.fft.rfftfreq(n, 1 / fs), amplitude


def welch_psd(
    signal: np.ndarray, fs: float, segment_samples: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density by Welch's method, with a Hann window and 50% overlap.

    Averaging segments gives a smoother estimate but coarser resolution (``fs / segment_samples``).

    Args:
        signal: Samples along the last axis.
        fs: Sampling rate in Hz.
        segment_samples: Segment length; None uses the whole signal, for the finest resolution.

    Returns:
        Frequencies in Hz, and power density in units squared per Hz.
    """
    return welch(signal, fs, window="hann", nperseg=segment_samples or signal.shape[-1], axis=-1)


def peak_in_band(
    freqs: np.ndarray, values: np.ndarray, centre_hz: float, half_width_hz: float
) -> tuple[float, float]:
    """Frequency and height of the largest value within ``centre_hz`` +/- ``half_width_hz``.

    Raises:
        ValueError: If no frequency bin falls inside the band.
    """
    inside = np.flatnonzero(np.abs(freqs - centre_hz) <= half_width_hz)
    if inside.size == 0:
        raise ValueError(f"no frequency bin within {half_width_hz} Hz of {centre_hz} Hz")
    best = inside[np.argmax(values[inside])]
    return float(freqs[best]), float(values[best])
