"""Frequency-domain features: where in the spectrum the energy sits."""

import numpy as np

from pdm.dsp.spectrum import welch_psd

SHAFT_HARMONICS = (1, 2, 3)


def band_name(low_hz: float, high_hz: float) -> str:
    """Feature name for an energy band, e.g. ``band_1000_2000``."""
    return f"band_{low_hz:.0f}_{high_hz:.0f}"


def freq_features(
    windows: np.ndarray, fs: float, rpm: float, band_edges_hz: tuple[float, ...]
) -> dict[str, np.ndarray]:
    """Compute all frequency-domain features.

    Only frequencies up to the last band edge are used. Above it lies the low-pass roll-off, which
    says something about the recording equipment and nothing about the bearing.

    Args:
        windows: Shape (n_windows, size).
        fs: Sampling rate in Hz.
        rpm: Shaft speed.
        band_edges_hz: Edges of neighbouring energy bands, ascending.

    Returns:
        Feature name to array of length n_windows.
    """
    freqs, psd = welch_psd(windows, fs)
    used = (freqs > 0) & (freqs < band_edges_hz[-1])
    freqs, psd = freqs[used], psd[:, used]
    share = psd / psd.sum(axis=-1, keepdims=True)

    centroid = share @ freqs
    spread = np.sqrt(np.sum(share * (freqs - centroid[:, None]) ** 2, axis=-1))
    entropy = -np.sum(share * np.log(share + 1e-300), axis=-1) / np.log(freqs.size)
    features = {
        "spectral_centroid": centroid,
        "spectral_spread": spread,
        "spectral_entropy": entropy,
    }
    for low, high in zip(band_edges_hz[:-1], band_edges_hz[1:], strict=True):
        inside = (freqs >= low) & (freqs < high)
        features[band_name(low, high)] = share[:, inside].sum(axis=-1)

    bin_hz = freqs[1] - freqs[0]
    for harmonic in SHAFT_HARMONICS:
        inside = np.abs(freqs - harmonic * rpm / 60) <= bin_hz
        # The power in the bins around a tone, converted back to the amplitude of a sine.
        features[f"shaft_{harmonic}x"] = np.sqrt(2 * psd[:, inside].sum(axis=-1) * bin_hz)
    return features
