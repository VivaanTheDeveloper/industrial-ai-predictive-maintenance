"""Reproduce the original MATLAB project's figures and numbers: ``python -m pdm.dsp_figure``."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdm.config import PROJECT_ROOT, load_config
from pdm.dsp.envelope import envelope_spectrum
from pdm.dsp.spectrum import amplitude_spectrum, peak_in_band
from pdm.features.time_domain import kurtosis, rms
from pdm.synthetic import BPFO_HZ, CONDITIONS, FS_HZ

TITLES = {"healthy": "Healthy", "unbalance": "Unbalance", "bearing_fault": "Bearing fault"}
INK, MUTED, GRID, LINE = "#191919", "#666666", "#e6e6e6", "#257de0"
MAX_HZ = 500


def main() -> None:
    """Write ``dsp_reproduction.png`` and ``dsp_reproduction.json`` to the results folder."""
    config = load_config()
    results_dir = PROJECT_ROOT / config.paths.results
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    figure, axes = plt.subplots(3, 3, figsize=(13, 9), sharey="row", layout="constrained")
    numbers = {}
    for column, (name, generate) in enumerate(CONDITIONS.items()):
        signal = generate(np.random.default_rng(config.seed))
        freqs, amplitude = amplitude_spectrum(signal, FS_HZ)
        env_freqs, env_psd = envelope_spectrum(signal, FS_HZ, config.envelope.band_hz)
        shown = (env_freqs > 0) & (env_freqs <= MAX_HZ)
        env_db = 10 * np.log10(env_psd[shown])
        numbers[name] = {
            "rms": round(float(rms(signal)), 3),
            "kurtosis": round(float(kurtosis(signal)), 2),
            "amplitude_at_30_hz": round(peak_in_band(freqs, amplitude, 30, 1)[1], 3),
            "envelope_median_db": round(float(np.median(env_db)), 1),
            "envelope_db_at_bpfo_harmonics": [
                round(peak_in_band(env_freqs[shown], env_db, h * BPFO_HZ, 1)[1], 1)
                for h in range(1, 5)
            ],
        }

        time_ax, fft_ax, env_ax = axes[:, column]
        window = slice(0, int(0.1 * FS_HZ))
        time_ax.plot(np.arange(signal.size)[window] / FS_HZ * 1000, signal[window], LINE, lw=1)
        time_ax.set_title(
            f"{TITLES[name]}\nRMS {numbers[name]['rms']:.3f}, "
            f"kurtosis {numbers[name]['kurtosis']:.2f}",
            loc="left",
            fontweight="bold",
        )
        time_ax.set_xlabel("Time (ms)")
        keep = freqs <= MAX_HZ
        fft_ax.plot(freqs[keep], amplitude[keep], LINE, lw=1.5)
        fft_ax.set_xlabel("Frequency (Hz)")
        for harmonic in range(1, 5):
            env_ax.axvline(harmonic * BPFO_HZ, color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
        env_ax.plot(env_freqs[shown], env_db, LINE, lw=1, zorder=2)
        env_ax.set_xlabel("Frequency (Hz)")
        for ax in (time_ax, fft_ax, env_ax):
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.margins(x=0)

    axes[0, 0].set_ylabel("Signal (simulated)")
    axes[1, 0].set_ylabel("FFT amplitude")
    axes[2, 0].set_ylabel("Envelope power (dB/Hz)")
    axes[2, 2].set_title("Dashed lines: 120 Hz and harmonics", loc="left", fontsize=9, color=MUTED)
    title = "Simulated signals from the MATLAB project, reproduced in Python"
    figure.suptitle(title, x=0.01, ha="left")
    figure.savefig(results_dir / "dsp_reproduction.png", dpi=150)
    plt.close(figure)
    (results_dir / "dsp_reproduction.json").write_text(
        json.dumps(numbers, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
