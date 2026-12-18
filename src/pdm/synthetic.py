"""Synthetic machine signals, ported from the original MATLAB DSP project.

Because the right answer is known exactly, these signals test the DSP code. They are never used to
train or score the real-data models.
"""

from collections.abc import Callable

import numpy as np

FS_HZ = 20_000
DURATION_S = 2.0
SHAFT_HZ = 30.0  # 1800 RPM
BPFO_HZ = 120.0
RESONANCE_HZ = 3_000.0

# The report does not state these two. They were fitted so the bearing signal reproduces both
# values it does state: RMS 0.102 and kurtosis 4.87.
RESONANCE_GAIN = 0.430
RESONANCE_DECAY_PER_S = 1_230.0


def _shaft_plus_noise(
    amplitude: float, noise_std: float, rng: np.random.Generator, fs: int, duration_s: float
) -> np.ndarray:
    t = np.arange(round(fs * duration_s)) / fs
    return amplitude * np.sin(2 * np.pi * SHAFT_HZ * t) + rng.normal(0, noise_std, t.size)


def healthy(
    rng: np.random.Generator, fs: int = FS_HZ, duration_s: float = DURATION_S
) -> np.ndarray:
    """Small sine at shaft speed plus noise."""
    return _shaft_plus_noise(0.2, 0.05, rng, fs, duration_s)


def unbalance(
    rng: np.random.Generator, fs: int = FS_HZ, duration_s: float = DURATION_S
) -> np.ndarray:
    """The healthy signal with a three times larger shaft-speed sine.

    An off-centre mass pulls outwards once per revolution, so the fault appears at 1x shaft speed.
    """
    return _shaft_plus_noise(0.6, 0.05, rng, fs, duration_s)


def impulse_train(rate_hz: float, fs: int, n_samples: int) -> np.ndarray:
    """Unit impulses at ``rate_hz``, each placed on the nearest sample.

    At 20 kHz a 120 Hz period is 166.67 samples, so gaps alternate between 166 and 167. That
    pattern repeats every third impulse and adds small peaks at 40 Hz spacing. The original MATLAB
    envelope plot has peaks at the same spacing, probably for the same reason.
    """
    positions = np.round(np.arange(0, n_samples / fs, 1 / rate_hz) * fs).astype(int)
    train = np.zeros(n_samples)
    train[positions[positions < n_samples]] = 1.0
    return train


def bearing_fault(
    rng: np.random.Generator, fs: int = FS_HZ, duration_s: float = DURATION_S
) -> np.ndarray:
    """Outer-race fault: 120 Hz impacts, each ringing a 3 kHz resonance.

    The ringing is an FIR filter whose impulse response is a decaying sine. The weak shaft-speed
    sine is not mentioned in the report's text but is the largest peak in its spectrum plot.
    """
    base = _shaft_plus_noise(0.1, 0.03, rng, fs, duration_s)
    t = np.arange(round(0.01 * fs)) / fs
    ringing = np.exp(-RESONANCE_DECAY_PER_S * t) * np.sin(2 * np.pi * RESONANCE_HZ * t)
    impacts = np.convolve(impulse_train(BPFO_HZ, fs, base.size), RESONANCE_GAIN * ringing)
    return base + impacts[: base.size]


CONDITIONS: dict[str, Callable[..., np.ndarray]] = {
    "healthy": healthy,
    "unbalance": unbalance,
    "bearing_fault": bearing_fault,
}
