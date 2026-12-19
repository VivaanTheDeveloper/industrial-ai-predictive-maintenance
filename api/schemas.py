"""Request and response formats."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pdm.alerts import State
from pdm.inference import MAX_FS_HZ, MAX_SAMPLES, RPM_LIMITS

Number = Annotated[float, Field(allow_inf_nan=False)]
SamplingRate = Annotated[int, Field(gt=0, le=MAX_FS_HZ, description="Sampling rate in Hz")]
Rpm = Annotated[float, Field(ge=RPM_LIMITS[0], le=RPM_LIMITS[1], description="Shaft speed in RPM")]


class PredictRequest(BaseModel):
    """One drive-end acceleration signal, in g."""

    model_config = ConfigDict(extra="forbid")

    signal: Annotated[list[Number], Field(min_length=1, max_length=MAX_SAMPLES)]
    fs: SamplingRate
    rpm: Rpm
    sensor: Literal["DE"] = "DE"  # the model has only seen the drive-end sensor


class _FromObject(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class WindowResult(_FromObject):
    """Result for one window."""

    start_s: float
    predicted: str
    probabilities: dict[str, float]
    p_fault: float
    state: State


class EvidenceResult(_FromObject):
    """Strongest envelope peak near one defect frequency."""

    defect: str
    expected_hz: float
    found_hz: float
    ratio: float
    strength: float
    clear: bool


class AlertResult(_FromObject):
    """State after the last window."""

    state: State
    message: str
    fault_type: str | None
    confidence: float | None
    evidence: str | None
    action: str | None


class PredictResponse(BaseModel):
    """Full diagnosis."""

    windows: list[WindowResult]
    alert: AlertResult
    evidence: list[EvidenceResult]
    notes: list[str]
    latency_ms: float
    model_version: str


class HealthResponse(BaseModel):
    """Service status."""

    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    """What the served model is and how it was tested."""

    model_id: str
    model_version: str
    classes: list[str]
    features: list[str]
    training: dict[str, Any]
    alerts: dict[str, Any]
    metrics: dict[str, dict[str, float]]
