"""Envelope analysis: find how often a bearing is being struck.

An impact makes the structure ring at a few kHz. The ringing frequency says nothing about the
fault; the useful part is how often the ringing restarts. Band-passing keeps the ringing, the
Hilbert transform gives its outline (the envelope), and the spectrum of that outline shows the
impact rate.
"""

import numpy as np
from scipy.signal import hilbert

from pdm.dsp.filters import bandpass
from pdm.dsp.spectrum import welch_psd


def envelope(signal: np.ndarray, fs: float, band_hz: tuple[float, float]) -> np.ndarray:
    """Magnitude of the analytic signal after band-passing.

    Args:
        signal: Samples along the last axis.
        fs: Sampling rate in Hz.
        band_hz: Band containing the structural resonance.

    Returns:
        The envelope, same shape as the input.
    """
    return np.abs(hilbert(bandpass(signal, fs, band_hz), axis=-1))


def envelope_over_background(
    signal: np.ndarray,
    fs: float,
    band_hz: tuple[float, float],
    highest_hz: float,
    segment_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Envelope spectrum as multiples of its median level, up to ``highest_hz``.

    The alert message and the dashboard plot both use this, so they show the same numbers.
    """
    freqs, psd = envelope_spectrum(signal, fs, band_hz, segment_samples)
    wanted = (freqs > 0) & (freqs <= highest_hz)
    amplitude = np.sqrt(psd[wanted])
    return freqs[wanted], amplitude / np.median(amplitude)


def envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    band_hz: tuple[float, float],
    segment_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of the envelope.

    The mean is removed first. An envelope is never negative, so its mean would otherwise put a
    large peak at 0 Hz that leaks over the low defect frequencies.

    Args:
        signal: Samples along the last axis.
        fs: Sampling rate in Hz.
        band_hz: Band containing the structural resonance.
        segment_samples: Welch segment length; None uses the whole signal.

    Returns:
        Frequencies in Hz, and power density in units squared per Hz.
    """
    outline = envelope(signal, fs, band_hz)
    return welch_psd(outline - outline.mean(axis=-1, keepdims=True), fs, segment_samples)
