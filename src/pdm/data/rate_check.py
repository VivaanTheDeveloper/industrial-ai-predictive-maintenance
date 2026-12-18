"""Work out a recording's true sampling rate and shaft speed from the signal itself.

A rotating shaft produces spectral peaks at whole multiples ("orders") of its speed. If a 48 kHz
recording is wrongly read as 12 kHz, every frequency looks four times too low, so those peaks land
on quarter orders (0.25x, 0.5x, 0.75x...), where a real machine has nothing. That makes
quarter-order energy a direct test for the mistake.
"""

from dataclasses import dataclass

import numpy as np

QUARTER_ORDERS = (0.25, 0.5, 0.75, 1.25, 1.5, 1.75)
WHOLE_ORDERS = tuple(range(1, 9))
# On the real files: at least 15.9 for the Normal files, at most 1.8 for the 12 kHz files.
QUARTER_ORDER_THRESHOLD = 5.0


@dataclass(frozen=True)
class Spectrum:
    """Magnitude spectrum, with frequency in cycles per sample so no rate is assumed."""

    magnitude: np.ndarray
    n_fft: int


def compute_spectrum(signal: np.ndarray) -> Spectrum:
    """Hann-windowed FFT, zero-padded 4x so narrow peaks are located precisely."""
    centred = signal - signal.mean()
    n_fft = 4 * centred.size
    return Spectrum(np.abs(np.fft.rfft(centred * np.hanning(centred.size), n_fft)), n_fft)


def order_snr(
    spectrum: Spectrum, rpm: float, fs: float, orders: tuple[float, ...] = WHOLE_ORDERS
) -> float:
    """Geometric-mean peak-to-local-median ratio at multiples of shaft speed."""
    shaft = rpm / 60 / fs
    half_width = int(0.12 * shaft * spectrum.n_fft)
    ratios = []
    for order in orders:
        centre = round(order * shaft * spectrum.n_fft)
        peak = spectrum.magnitude[centre - 3 : centre + 4].max()
        background = np.median(spectrum.magnitude[centre - half_width : centre + half_width])
        ratios.append(peak / background)
    return float(np.exp(np.log(ratios).mean()))


def estimate_rpm(spectrum: Spectrum, rpm_guess: float, fs: float, search: float = 0.03) -> float:
    """Shaft speed whose harmonics best match the spectrum, within +/- ``search`` of the guess."""
    candidates = np.arange(rpm_guess * (1 - search), rpm_guess * (1 + search), 0.1)
    scores = [order_snr(spectrum, rpm, fs) for rpm in candidates]
    return float(candidates[int(np.argmax(scores))])


def detect_rate(spectrum: Spectrum, rpm_guess: float) -> tuple[int, float]:
    """Decide between 12 kHz and 48 kHz.

    Args:
        spectrum: Output of :func:`compute_spectrum`.
        rpm_guess: Recorded or nominal speed.

    Returns:
        The sampling rate in Hz, and the quarter-order ratio the decision is based on.
    """
    rpm = estimate_rpm(spectrum, rpm_guess, fs=48_000)
    ratio_if_48k = order_snr(spectrum, rpm, 12_000, QUARTER_ORDERS)
    return (48_000 if ratio_if_48k > QUARTER_ORDER_THRESHOLD else 12_000), ratio_if_48k
