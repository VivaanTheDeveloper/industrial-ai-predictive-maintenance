"""Typed loader for ``configs/default.yaml``.

The YAML is validated on load, so a typo or an impossible value fails immediately with a clear
message instead of silently changing an experiment.
"""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

PositiveFloat = Annotated[float, Field(gt=0)]
Probability = Annotated[float, Field(gt=0, lt=1)]
OverlapFraction = Annotated[float, Field(ge=0, lt=1)]


class _Section(BaseModel):
    """Base for config sections: unknown keys are errors and values cannot be reassigned."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    """Project folders, relative to the repository root."""

    manifest: Path
    raw: Path
    interim: Path
    processed: Path
    demo: Path
    results: Path
    models: Path


class SignalConfig(_Section):
    """Common sampling rate and sensor channel."""

    fs_hz: Annotated[int, Field(gt=0)]
    sensor: Literal["DE", "FE", "BA"]
    lowpass_pass_hz: PositiveFloat
    lowpass_stop_hz: PositiveFloat

    @model_validator(mode="after")
    def _lowpass_edges_are_ordered(self) -> Self:
        if not self.lowpass_pass_hz < self.lowpass_stop_hz < self.fs_hz / 2:
            raise ValueError("need lowpass_pass_hz < lowpass_stop_hz < fs_hz / 2")
        return self


class SegmentationConfig(_Section):
    """How recordings are cut into windows."""

    window_samples: Annotated[int, Field(gt=0)]
    train_overlap: OverlapFraction
    # Overlapping evaluation windows would count the same evidence twice, so only 0 is accepted.
    eval_overlap: Annotated[float, Field(ge=0, le=0)]


class EnvelopeConfig(_Section):
    """Envelope-analysis settings."""

    band_hz: tuple[PositiveFloat, PositiveFloat]
    tolerance: Annotated[float, Field(gt=0, lt=1)]
    harmonics: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _band_is_ordered(self) -> Self:
        low, high = self.band_hz
        if low >= high:
            raise ValueError(f"envelope band must be [low, high], got [{low}, {high}]")
        return self


class FeaturesConfig(_Section):
    """Feature-extraction settings."""

    band_edges_hz: tuple[Annotated[float, Field(ge=0)], ...]

    @model_validator(mode="after")
    def _edges_ascend(self) -> Self:
        edges = self.band_edges_hz
        if len(edges) < 2 or any(a >= b for a, b in zip(edges, edges[1:], strict=False)):
            raise ValueError(f"band_edges_hz must be ascending, got {edges}")
        return self


class BearingConfig(_Section):
    """Defect frequencies as multiples of shaft frequency."""

    bpfi: PositiveFloat
    bpfo: PositiveFloat
    bsf: PositiveFloat
    ftf: PositiveFloat


class DatasetConfig(_Section):
    """Which CWRU recordings are used."""

    fault_sizes_in: tuple[PositiveFloat, ...]


class SplitsConfig(_Section):
    """Motor loads used for training and for the held-out test."""

    loads_hp: tuple[int, ...]
    test_load_hp: int

    @model_validator(mode="after")
    def _test_load_exists(self) -> Self:
        if self.test_load_hp not in self.loads_hp:
            raise ValueError(f"test_load_hp={self.test_load_hp} is not in loads_hp={self.loads_hp}")
        return self

    @property
    def train_loads_hp(self) -> tuple[int, ...]:
        """Loads available for training and cross-validation."""
        return tuple(load for load in self.loads_hp if load != self.test_load_hp)


class AlertsConfig(_Section):
    """When to warn, when to clear the warning, and what to suggest."""

    clear_below: Probability
    watch_at: Probability
    alarm_at: Probability
    alarm_windows: Annotated[int, Field(ge=1)]
    history_windows: Annotated[int, Field(ge=1)]
    clear_windows: Annotated[int, Field(ge=1)]
    min_evidence: PositiveFloat
    actions: dict[str, str]

    @model_validator(mode="after")
    def _levels_are_ordered(self) -> Self:
        if not self.clear_below < self.watch_at <= self.alarm_at:
            raise ValueError("need clear_below < watch_at <= alarm_at")
        if self.alarm_windows > self.history_windows:
            raise ValueError("alarm_windows cannot exceed history_windows")
        return self


class Config(_Section):
    """Full project configuration."""

    seed: int
    paths: PathsConfig
    signal: SignalConfig
    segmentation: SegmentationConfig
    envelope: EnvelopeConfig
    features: FeaturesConfig
    bearing: BearingConfig
    dataset: DatasetConfig
    splits: SplitsConfig
    alerts: AlertsConfig
    # Passed straight to each library, which checks its own settings.
    models: dict[str, dict[str, Any]]

    @model_validator(mode="after")
    def _features_stay_below_lowpass(self) -> Self:
        if self.features.band_edges_hz[-1] > self.signal.lowpass_pass_hz:
            raise ValueError("feature bands must not extend past lowpass_pass_hz")
        return self

    @model_validator(mode="after")
    def _band_below_nyquist(self) -> Self:
        # A sampled signal holds no information above fs/2, so a filter edge there is meaningless.
        nyquist = self.signal.fs_hz / 2
        if self.envelope.band_hz[1] >= nyquist:
            raise ValueError(
                f"envelope band edge {self.envelope.band_hz[1]} Hz must be below "
                f"the Nyquist frequency ({nyquist} Hz)"
            )
        return self


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read and validate a YAML config file.

    Args:
        path: YAML file to load. Defaults to ``configs/default.yaml``.

    Returns:
        The validated, read-only configuration.
    """
    with Path(path).open(encoding="utf-8") as file:
        return Config.model_validate(yaml.safe_load(file))
