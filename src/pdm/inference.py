"""Diagnose a vibration signal. Every answer the API gives comes from here."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from pdm.alerts import State, track
from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.dsp.bearing_freqs import defect_frequencies
from pdm.dsp.conditioning import condition
from pdm.dsp.envelope import envelope_spectrum
from pdm.dsp.spectrum import peak_in_band
from pdm.evaluate import NORMAL
from pdm.features.build import compute_features
from pdm.features.sets import add_relative_features
from pdm.segment import extract_windows, window_starts

RPM_LIMITS = (600, 6000)
MAX_FS_HZ = 200_000
MAX_SAMPLES = 2_000_000
EVIDENCE_TOLERANCE = 0.01  # real peaks sit within 0.5%; 2% picks up unrelated peaks near 2xBSF
EVIDENCE_SEGMENT = 32_768  # 2.7 s: fine frequency steps, and averaging on longer signals
# A damaged ball strikes both races on every turn, so its impacts come at twice the spin frequency.
DEFECT_OF = {"inner_race": "BPFI", "ball": "2xBSF", "outer_race": "BPFO"}


class SignalError(ValueError):
    """The input cannot be diagnosed. The message is safe to show to the user."""


@dataclass(frozen=True)
class Window:
    """Result for one window."""

    start_s: float
    predicted: str
    probabilities: dict[str, float]
    p_fault: float
    state: State


@dataclass(frozen=True)
class Evidence:
    """Strongest envelope peak near one defect frequency."""

    defect: str
    expected_hz: float
    found_hz: float
    ratio: float
    strength: float
    clear: bool


@dataclass(frozen=True)
class Alert:
    """Current state and, unless it is normal, the likely fault and what to do."""

    state: State
    message: str
    fault_type: str | None = None
    confidence: float | None = None
    evidence: str | None = None
    action: str | None = None


@dataclass(frozen=True)
class Diagnosis:
    """Everything known about one signal."""

    windows: list[Window]
    alert: Alert
    evidence: list[Evidence]
    notes: list[str]


class Diagnoser:
    """A saved model together with the exact signal processing it was trained with."""

    def __init__(self, model_dir: Path, config: Config | None = None) -> None:
        """Load the model and its description.

        Signal settings come from the model's own metadata, not from today's config file, so
        editing the config cannot silently change what a saved model receives. Alert settings are
        not part of the model and do come from the config.

        The model file is a pickle, which can run code when loaded: only load files from this repo.
        """
        self.metadata: dict[str, Any] = json.loads(
            (model_dir / "metadata.json").read_text(encoding="utf-8")
        )
        current = config or load_config()
        self.config = Config.model_validate(current.model_dump() | self.metadata["config"])
        self.model = joblib.load(model_dir / "model.joblib")
        self.classes = [str(label) for label in self.model.classes_]
        self.version = f"{self.metadata['model_id']}@{self.metadata['git_commit'][:7]}"

    def prepare(self, signal: np.ndarray, fs: int, rpm: float) -> np.ndarray:
        """Check the input and bring it to the form the model was trained on.

        Raises:
            SignalError: If the signal cannot be diagnosed.
        """
        target = self.config.signal.fs_hz
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 1:
            raise SignalError("the signal must be a single channel")
        if signal.size > MAX_SAMPLES:
            raise SignalError(f"the signal is longer than {MAX_SAMPLES} samples")
        if not np.isfinite(signal).all():
            raise SignalError("the signal contains NaN or infinity")
        if not target <= fs <= MAX_FS_HZ:
            raise SignalError(
                f"fs must be between {target} and {MAX_FS_HZ} Hz: the model uses vibration up to "
                f"{self.config.signal.lowpass_pass_hz:.0f} Hz, which slower sampling cannot capture"
            )
        if not RPM_LIMITS[0] <= rpm <= RPM_LIMITS[1]:
            raise SignalError(f"rpm must be between {RPM_LIMITS[0]} and {RPM_LIMITS[1]}")
        size = self.config.segmentation.window_samples
        if signal.size * target / fs < size:
            raise SignalError(
                f"the signal is too short: {size / target:.2f} s is needed, got "
                f"{signal.size / fs:.2f} s"
            )
        # A dead sensor must never be reported as a healthy machine. This has to be checked here:
        # filtering turns a flat line into tiny ripples, which the model calls normal.
        half_window = int(size * fs / target / 2)
        blocks = signal[: signal.size // half_window * half_window].reshape(-1, half_window)
        if (np.ptp(blocks, axis=1) <= 1e-9 * np.abs(signal).max()).any():
            raise SignalError("part of the signal is flat: check the sensor")
        return condition(signal, fs, self.config.signal)

    def probabilities(self, windows: np.ndarray, rpm: float) -> np.ndarray:
        """Class probabilities for conditioned windows, in the order of ``classes``."""
        table = add_relative_features(compute_features(windows, rpm, self.config))
        return self.model.predict_proba(table[self.metadata["features"]])

    def diagnose(self, signal: np.ndarray, fs: int, rpm: float) -> Diagnosis:
        """Diagnose a signal of one or more windows.

        Args:
            signal: Drive-end acceleration in g.
            fs: Sampling rate in Hz.
            rpm: Shaft speed.

        Returns:
            Results per window and the alert state after the last window.

        Raises:
            SignalError: If the input cannot be diagnosed.
        """
        conditioned = self.prepare(signal, fs, rpm)
        size, rate = self.config.segmentation.window_samples, self.config.signal.fs_hz
        starts = window_starts(conditioned.size, size, 0.0)
        table = self.probabilities(extract_windows(conditioned, starts, size), rpm)
        p_fault = 1 - table[:, self.classes.index(NORMAL)]
        states = track(p_fault, self.config.alerts)
        windows = [
            Window(
                start_s=float(start / rate),
                predicted=self.classes[int(row.argmax())],
                probabilities=dict(zip(self.classes, map(float, row), strict=True)),
                p_fault=float(p),
                state=state,
            )
            for start, row, p, state in zip(starts, table, p_fault, states, strict=True)
        ]

        # Judge the fault only on the part since the warning began, so healthy vibration from
        # before it does not water down the result.
        quiet = [i for i, state in enumerate(states) if state is State.NORMAL]
        first = quiet[-1] + 1 if quiet and states[-1] is not State.NORMAL else 0
        evidence = self.find_evidence(conditioned[starts[first] :], rpm)
        return Diagnosis(
            windows=windows,
            alert=self.build_alert(windows[first:], evidence),
            evidence=evidence,
            notes=self.notes(fs, rpm),
        )

    def find_evidence(self, conditioned: np.ndarray, rpm: float) -> list[Evidence]:
        """Look for an envelope peak at each defect frequency."""
        rate, settings = self.config.signal.fs_hz, self.config.envelope
        segment = min(conditioned.size, EVIDENCE_SEGMENT)
        freqs, psd = envelope_spectrum(conditioned, rate, settings.band_hz, segment)
        amplitude = np.sqrt(psd)
        found = defect_frequencies(rpm, self.config.bearing)
        centres = {"BPFI": found.bpfi, "BPFO": found.bpfo, "2xBSF": 2 * found.bsf}
        highest = 1.1 * settings.harmonics * max(centres.values())
        background = np.median(amplitude[(freqs > 0) & (freqs <= highest)])
        result = []
        for defect, centre in centres.items():
            half_width = max(EVIDENCE_TOLERANCE * centre, freqs[1] - freqs[0])
            peak_hz, height = peak_in_band(freqs, amplitude, centre, half_width)
            strength = float(height / background)
            clear = strength >= self.config.alerts.min_evidence
            result.append(Evidence(defect, centre, peak_hz, peak_hz / centre, strength, clear))
        return result

    def build_alert(self, windows: list[Window], evidence: list[Evidence]) -> Alert:
        """Describe the current state in words."""
        state = windows[-1].state
        if state is State.NORMAL:
            return Alert(state, "No fault detected.")
        suspicious = [w for w in windows if w.p_fault >= self.config.alerts.watch_at]
        average = {
            label: float(np.mean([w.probabilities[label] for w in suspicious]))
            for label in self.classes
            if label != NORMAL
        }
        fault = max(average, key=average.get)
        peak = next(item for item in evidence if item.defect == DEFECT_OF[fault])
        if peak.clear:
            support = (
                f"Envelope peak at {peak.ratio:.3f} x {peak.defect} ({peak.found_hz:.1f} Hz), "
                f"{peak.strength:.1f} times the background."
            )
        else:
            support = f"No clear envelope peak at {peak.defect}, so the fault type is less certain."
        name = fault.replace("_", " ")
        return Alert(
            state=state,
            message=f"{state.value.capitalize()}: likely {name} fault ({average[fault]:.0%}).",
            fault_type=fault,
            confidence=average[fault],
            evidence=support,
            action=self.config.alerts.actions[fault],
        )

    def notes(self, fs: int, rpm: float) -> list[str]:
        """Things the user should know about how the input was handled."""
        notes = []
        rate = self.config.signal.fs_hz
        if fs != rate:
            notes.append(f"Resampled from {fs} Hz to {rate} Hz with an anti-aliasing filter.")
        low, high = self.metadata["train_rpm"]
        if not 0.98 * low <= rpm <= 1.02 * high:
            notes.append(f"The model was trained at {low} to {high} RPM; {rpm:g} RPM is untested.")
        return notes


def default_model_dir() -> Path:
    """Folder of the model chosen in M7."""
    frozen = json.loads((PROJECT_ROOT / "configs" / "final_models.json").read_text("utf-8"))
    return PROJECT_ROOT / load_config().paths.models / frozen["final_model"]
