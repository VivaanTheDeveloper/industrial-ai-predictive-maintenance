import io
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests
import streamlit as st
from conftest import FS, RPM, SIZE, make_signal
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import main
from dashboard import client, views
from pdm.config import PROJECT_ROOT, load_config
from pdm.demo import SAMPLES, make_sample

PAGE = "from dashboard import views\nviews.choose_signal()\nviews.{}()"


@pytest.fixture(scope="module")
def api(model_dir):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_DIR", str(model_dir))
        with TestClient(main.app) as running:
            yield running


@pytest.fixture(autouse=True)
def setup(api, monkeypatch, tmp_path):
    """Two sample signals, and the real API answering without a network."""
    parts = {
        "1 Healthy": [make_signal("normal", 8)],
        "2 Splice": [make_signal("normal", 8), make_signal("inner_race", 9)],
    }
    for name, signals in parts.items():
        signal = np.concatenate(signals)
        np.savez(tmp_path / f"{name}.npz", signal=signal, fs=FS, rpm=float(RPM), source="test")
    monkeypatch.setattr(views, "DEMO_DIR", tmp_path)

    def send(method, url, json=None, timeout=None):
        return api.request(method, url.removeprefix(client.API_URL), json=json)

    monkeypatch.setattr(client.requests, "request", send)
    # TestClient answers with httpx, which names this property differently.
    monkeypatch.setattr("httpx.Response.ok", property(lambda r: r.is_success), raising=False)
    st.cache_data.clear()


def open_page(name: str, choice: str | None = None) -> AppTest:
    page = AppTest.from_string(PAGE.format(name), default_timeout=60).run()
    if choice:
        page.selectbox(key="choice").select(choice).run()
    assert not page.exception
    return page


def test_app_opens_on_the_status_page():
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Machine status"
    assert "Normal" in app.success[0].value


def test_status_shows_the_alarm():
    page = open_page("status", "Splice")
    assert "Alarm" in page.error[0].value
    assert page.metric[0].value == "Inner race"
    assert any("times the background" in text.value for text in page.markdown)


def test_status_explains_a_stopped_api(monkeypatch):
    def refuse(*_, **__):
        raise requests.ConnectionError

    monkeypatch.setattr(client.requests, "request", refuse)
    page = open_page("status")
    assert "make serve" in page.error[0].value
    assert not page.metric


def test_explorer():
    page = open_page("explorer", "Splice")
    assert len(page.get("plotly_chart")) == 3
    page.slider[0].set_value(2.0).run()
    assert not page.exception


def test_live_replay_raises_the_alarm_once_the_fault_arrives():
    page = open_page("live", "Splice")
    assert "Press Start" in page.info[0].value
    page.button(key="toggle").click().run()
    states = []
    for _ in range(8 * FS // SIZE + 1):
        shown = [*page.success, *page.warning, *page.error]
        states.append(shown[0].value.split()[2])
        page.run()
    assert not page.exception
    changes = [s for i, s in enumerate(states) if i == 0 or s != states[i - 1]]
    assert changes == ["Normal", "Watch", "Alarm"]
    assert page.button(key="toggle").label == "Start"  # it stops at the end
    assert list(page.dataframe[0].value["State"]) == ["Normal", "Watch", "Alarm"]


def test_choosing_another_signal_resets_the_replay():
    page = open_page("live", "Splice")
    page.button(key="toggle").click().run()
    page.selectbox(key="choice").select("Healthy").run()
    assert "Press Start" in page.info[0].value


def test_report_numbers_come_from_results():
    table = pd.read_csv(PROJECT_ROOT / "results" / "comparison.csv").set_index("model")
    page = open_page("report")
    expected = table.loc["B1 Logistic regression"]
    assert page.metric[0].value == f"{expected['test_new_load']:.3f}"
    assert page.metric[1].value == f"{expected['test_new_size']:.3f}"


def test_about_states_the_limits():
    assert "does not predict when" in open_page("about").markdown[0].value


def test_upload(monkeypatch):
    page = open_page("status", views.UPLOAD)
    assert "upload a file" in page.info[0].value

    file = io.BytesIO("\n".join(map(str, make_signal("outer_race"))).encode())
    file.name = "mine.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: file)
    page.run()
    assert page.metric[0].value == "Outer race"

    short = io.BytesIO(b"1\n2\n3")
    short.name = "short.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: short)
    page.run()
    assert "too short" in page.error[0].value

    short.name = "short.txt"
    page.run()
    assert "Could not read" in page.error[0].value


def test_api_errors_are_readable():
    with pytest.raises(client.ApiError, match="rpm: Input should be greater"):
        client.predict(make_signal("normal"), FS, 1)


def test_demo_samples_are_joined(monkeypatch):
    class Recording:
        signal = np.ones(48_000 * 6)

    monkeypatch.setattr("pdm.demo.load_mat", lambda *_: Recording)
    rows = [
        pd.Series({"file_id": 1, "name": "a", "fs": 48_000, "rpm": 1725}),
        pd.Series({"file_id": 2, "name": "b", "fs": 48_000, "rpm": 1721}),
    ]
    sample = make_sample(rows, PROJECT_ROOT, load_config())
    assert sample["signal"].size == 10 * FS
    assert sample["rpm"] == 1721
    # The app strips a two-character prefix that only sets the order.
    assert all(name[0].isdigit() and name[1] == " " for name in SAMPLES)


def test_time_is_shown_in_the_viewers_zone(monkeypatch):
    """Docker runs on UTC, so the server's own clock would be hours out."""
    monkeypatch.setattr(st, "context", SimpleNamespace(timezone="Asia/Kolkata"))
    assert views.clock(datetime(2026, 1, 1, 6, 0, tzinfo=UTC)) == "11:30:00"
