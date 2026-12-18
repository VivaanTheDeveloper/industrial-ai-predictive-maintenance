"""Envelope-domain features: how strongly each bearing defect frequency shows up."""

import numpy as np

from pdm.config import BearingConfig, EnvelopeConfig
from pdm.dsp.bearing_freqs import defect_frequencies
from pdm.dsp.envelope import envelope_spectrum

DEFECTS = ("bpfi", "bpfo", "bsf", "bsf2")


def defect_strengths(
    signal: np.ndarray,
    fs: float,
    rpm: float,
    bearing: BearingConfig,
    settings: EnvelopeConfig,
) -> dict[str, np.ndarray]:
    """Envelope-spectrum amplitude at each defect frequency, relative to the background.

    A ratio is used instead of a raw amplitude so that a louder machine does not look more faulty.
    A value near 1 to 3 is ordinary noise, because the peak is the largest of several bins.

    Args:
        signal: Samples along the last axis: one recording, or (n_windows, size).
        fs: Sampling rate in Hz.
        rpm: Shaft speed, which sets where each defect frequency lies.
        bearing: Defect ratios.
        settings: Band, tolerance and number of harmonics.

    Returns:
        Ratios keyed ``<defect>_h<harmonic>``. ``bsf2`` is twice the ball spin frequency, so
        ``bsf_h2`` would repeat ``bsf2_h1`` and is left out.
    """
    freqs, psd = envelope_spectrum(signal, fs, settings.band_hz)
    amplitude = np.sqrt(psd)
    found = defect_frequencies(rpm, bearing)
    centres = {"bpfi": found.bpfi, "bpfo": found.bpfo, "bsf": found.bsf, "bsf2": 2 * found.bsf}

    highest = 1.1 * settings.harmonics * max(centres.values())
    background = np.median(amplitude[..., (freqs > 0) & (freqs <= highest)], axis=-1)
    bin_hz = freqs[1] - freqs[0]
    strengths = {}
    for name in DEFECTS:
        for harmonic in range(1, settings.harmonics + 1):
            if name == "bsf" and harmonic == 2:
                continue
            centre = harmonic * centres[name]
            # In a short window one bin can be wider than the tolerance, so always search at least
            # one bin either side of the target.
            half_width = max(settings.tolerance * centre, bin_hz)
            inside = np.abs(freqs - centre) <= half_width
            strengths[f"{name}_h{harmonic}"] = amplitude[..., inside].max(axis=-1) / background
    return strengths
