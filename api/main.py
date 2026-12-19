"""The inference API: ``uvicorn api.main:app``."""

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import (
    AlertResult,
    EvidenceResult,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    Rpm,
    SamplingRate,
    WindowResult,
)
from pdm.data.upload import read_upload
from pdm.inference import Diagnoser, SignalError, default_model_dir

MAX_BODY_BYTES = 50_000_000
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once, so a missing model stops the service at startup."""
    model_dir = Path(os.environ["MODEL_DIR"]) if "MODEL_DIR" in os.environ else default_model_dir()
    app.state.diagnoser = Diagnoser(model_dir)
    logger.info(json.dumps({"event": "model_loaded", "version": app.state.diagnoser.version}))
    yield


app = FastAPI(
    title="Bearing fault diagnosis",
    description="Diagnoses a bearing's current condition. It does not predict remaining life.",
    lifespan=lifespan,
)


@app.middleware("http")
async def limit_and_log(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Refuse very large bodies, and log one JSON line per request without its signal."""
    started = time.perf_counter()
    length = request.headers.get("content-length", "0")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        response: Response = JSONResponse({"detail": "the request is too large"}, status_code=413)
    else:
        response = await call_next(request)
    entry = {
        "event": "request",
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "ms": round(1000 * (time.perf_counter() - started), 1),
    }
    logger.info(json.dumps(entry))
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    """Say what is wrong without repeating the input.

    FastAPI's default answer echoes the input. That would send back the whole signal, and it crashes
    on NaN, which JSON cannot represent.
    """
    details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()[:10]]
    return JSONResponse({"detail": details}, status_code=422)


def run(request: Request, signal: np.ndarray, fs: int, rpm: float) -> PredictResponse:
    """Diagnose a signal and time it."""
    diagnoser: Diagnoser = request.app.state.diagnoser
    started = time.perf_counter()
    try:
        result = diagnoser.diagnose(signal, fs, rpm)
    except SignalError as error:
        raise HTTPException(422, str(error)) from error
    latency_ms = 1000 * (time.perf_counter() - started)
    return PredictResponse(
        windows=[WindowResult.model_validate(window) for window in result.windows],
        alert=AlertResult.model_validate(result.alert),
        evidence=[EvidenceResult.model_validate(item) for item in result.evidence],
        notes=result.notes,
        latency_ms=latency_ms,
        model_version=diagnoser.version,
    )


@app.get("/health")
def health(request: Request) -> HealthResponse:
    """Whether the service is ready."""
    version = request.app.state.diagnoser.version
    return HealthResponse(status="ok", model_loaded=True, model_version=version)


@app.get("/model/info")
def model_info(request: Request) -> ModelInfoResponse:
    """Classes, features, training summary and test scores of the served model."""
    diagnoser: Diagnoser = request.app.state.diagnoser
    metadata = diagnoser.metadata
    summary = ("setting", "seed", "train_loads_hp", "train_rpm", "train_windows", "git_commit")
    return ModelInfoResponse(
        model_id=metadata["model_id"],
        model_version=diagnoser.version,
        classes=diagnoser.classes,
        features=metadata["features"],
        training={key: metadata[key] for key in summary},
        alerts=diagnoser.config.alerts.model_dump(exclude={"actions"}),
        metrics=metadata["test_metrics"],
    )


@app.post("/predict")
def predict(request: Request, body: PredictRequest) -> PredictResponse:
    """Diagnose a signal sent as JSON."""
    return run(request, np.array(body.signal), body.fs, body.rpm)


@app.post("/predict/file")
def predict_file(
    request: Request,
    file: Annotated[UploadFile, File(description=".mat (CWRU layout) or one-column .csv")],
    fs: Annotated[SamplingRate, Form()],
    rpm: Annotated[Rpm | None, Form()] = None,
) -> PredictResponse:
    """Diagnose an uploaded file. ``rpm`` is only optional if a ``.mat`` file contains it."""
    try:
        signal, file_rpm = read_upload(file.filename or "", file.file.read())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    speed = rpm if rpm is not None else file_rpm
    if speed is None:
        raise HTTPException(422, "the file does not state the shaft speed: send rpm")
    return run(request, signal, fs, speed)
