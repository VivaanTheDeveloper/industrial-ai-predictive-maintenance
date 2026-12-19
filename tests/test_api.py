import io
import json

import numpy as np
import pytest
from conftest import FS, RPM, SIZE, make_signal
from fastapi.testclient import TestClient
from scipy.io import savemat

from api import main
from pdm import benchmark
from pdm.data.upload import read_upload


@pytest.fixture(scope="module")
def client(model_dir):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_DIR", str(model_dir))
        with TestClient(main.app) as client:
            yield client


def body(**changes) -> dict:
    return {"signal": make_signal("inner_race").tolist(), "fs": FS, "rpm": RPM} | changes


def mat(**variables) -> bytes:
    file = io.BytesIO()
    savemat(file, variables)
    return file.getvalue()


def test_health_and_info(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "tiny@0123456",
    }
    info = client.get("/model/info").json()
    assert "normal" in info["classes"]
    assert info["metrics"]["new_load"]["macro_f1_mean"] == 0.5


def test_predict(client):
    response = client.post("/predict", json=body())
    assert response.status_code == 200
    result = response.json()
    assert result["alert"]["state"] == "alarm"
    assert result["alert"]["fault_type"] == "inner_race"
    assert len(result["windows"]) == 4 * FS // SIZE
    assert {item["defect"] for item in result["evidence"]} == {"BPFI", "BPFO", "2xBSF"}
    assert result["latency_ms"] > 0


@pytest.mark.parametrize(
    "changes",
    [
        {"signal": []},
        {"signal": [0.1] * 10},
        {"signal": ["a"] * SIZE},
        {"signal": [1.0] * SIZE},
        {"fs": 0},
        {"fs": 8_000},
        {"fs": 10**9},
        {"rpm": 0},
        {"rpm": 1e6},
        {"sensor": "FE"},
        {"extra": 1},
    ],
)
def test_invalid_input_is_refused(client, changes):
    assert client.post("/predict", json=body(**changes)).status_code == 422


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_gives_a_short_error(client, bad):
    content = json.dumps(body(signal=[bad] * SIZE))  # Python writes NaN, which JSON forbids
    response = client.post(
        "/predict", content=content, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert len(response.content) < 5000


def test_large_requests_are_refused(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BODY_BYTES", 100)
    assert client.post("/predict", json=body()).status_code == 413


def test_files(client):
    signal = make_signal("outer_race")
    csv = "\n".join(["acceleration", *map(str, signal)]).encode()
    files = {"file": ("a.csv", csv)}
    result = client.post("/predict/file", files=files, data={"fs": FS, "rpm": RPM})
    assert result.json()["alert"]["fault_type"] == "outer_race"
    missing = client.post("/predict/file", files=files, data={"fs": FS})
    assert missing.status_code == 422
    assert "shaft speed" in missing.json()["detail"]

    content = mat(X130_DE_time=signal[:, None], X130RPM=[[RPM]])
    result = client.post("/predict/file", files={"file": ("130.mat", content)}, data={"fs": FS})
    assert result.json()["alert"]["fault_type"] == "outer_race"
    bad = client.post("/predict/file", files={"file": ("a.txt", b"1")}, data={"fs": FS})
    assert bad.status_code == 422


def test_upload_picks_the_recording_named_by_the_file():
    two = mat(X098_DE_time=[1.0, 2.0], X099_DE_time=[3.0, 4.0])
    signal, rpm = read_upload("99.mat", two)
    np.testing.assert_array_equal(signal, [3, 4])
    assert rpm is None
    with pytest.raises(ValueError, match="exactly one"):
        read_upload("copy.mat", two)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("a.csv", b"1,2\n3,4", "one column"),
        ("a.csv", b"x\n1\noops", "not numbers"),
        ("a.csv", b"", "could not be read"),
        ("a.mat", b"junk", "could not be read"),
        ("a.mat", mat(other=[1.0]), "exactly one"),
        ("a.mat", mat(X001_DE_time="text"), "numbers"),
    ],
)
def test_bad_files(name, content, message):
    with pytest.raises(ValueError, match=message):
        read_upload(name, content)


def test_api_answers_over_http(model_dir, monkeypatch):
    """Start the real server process, as `make serve` and Docker do."""
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setattr(benchmark, "time_calls", lambda request: request() or {"called": True})
    body = {"signal": make_signal("ball").tolist(), "fs": FS, "rpm": RPM}
    assert benchmark.time_api(body) == {"called": True}


def test_benchmark_stops_if_the_api_cannot_start(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="did not start"):
        benchmark.time_api({})
