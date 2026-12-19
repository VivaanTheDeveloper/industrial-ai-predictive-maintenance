"""Calls to the inference API."""

import os
from typing import Any

import numpy as np
import requests

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    """The API is unreachable or refused the signal. The message can be shown to the user."""


def _call(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        response = requests.request(method, f"{API_URL}{path}", json=body, timeout=60)
    except requests.RequestException as error:
        message = f"The API at {API_URL} does not answer. Start it with `make serve`."
        raise ApiError(message) from error
    if response.ok:
        return response.json()
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = f"status {response.status_code}"
    if isinstance(detail, list):
        detail = "; ".join(f"{item['loc'][-1]}: {item['msg']}" for item in detail)
    raise ApiError(f"The API refused the request: {detail}")


def predict(signal: np.ndarray, fs: int, rpm: float) -> dict[str, Any]:
    """Diagnose a signal."""
    return _call("POST", "/predict", {"signal": signal.tolist(), "fs": fs, "rpm": rpm})


def model_info() -> dict[str, Any]:
    """Details of the served model."""
    return _call("GET", "/model/info")
