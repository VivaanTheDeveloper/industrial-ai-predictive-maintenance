"""The dashboard's pages."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts, client
from pdm.config import PROJECT_ROOT, load_config
from pdm.data.upload import read_upload
from pdm.dsp.bearing_freqs import defect_frequencies
from pdm.dsp.conditioning import condition
from pdm.dsp.envelope import envelope_over_background
from pdm.dsp.spectrum import amplitude_spectrum

CONFIG = load_config()
DEMO_DIR = PROJECT_ROOT / CONFIG.paths.demo
RESULTS = PROJECT_ROOT / CONFIG.paths.results
UPLOAD = "Upload a file"
VIEW_SECONDS = 0.35
STATES = {
    "normal": (st.success, ":material/check_circle:", "Normal"),
    "watch": (st.warning, ":material/visibility:", "Watch"),
    "alarm": (st.error, ":material/warning:", "Alarm"),
}
MODEL_IDS = {
    "B1 Logistic regression": "logistic_regression",
    "M1 Random forest": "random_forest",
    "M2 XGBoost": "xgboost",
    "M3 1D CNN": "cnn",
}


@dataclass(frozen=True)
class Signal:
    """The signal being looked at."""

    name: str
    samples: np.ndarray
    fs: int
    rpm: float
    source: str


def load_sample(path: Path) -> Signal:
    """Read one demo sample written by ``make demo-data``."""
    with np.load(path) as data:
        samples = data["signal"].astype(float)
        fs, rpm, source = int(data["fs"]), float(data["rpm"]), str(data["source"])
    return Signal(path.stem[2:], samples, fs, rpm, source)


@st.cache_data(ttl=600, max_entries=20, show_spinner="Asking the API")
def diagnose(samples: np.ndarray, fs: int, rpm: float) -> tuple[dict, datetime]:
    """Diagnosis from the API, and when it was made. Errors are not cached."""
    return client.predict(samples, fs, rpm), datetime.now(UTC)


@st.cache_data(ttl=600, show_spinner=False)
def served_model() -> dict:
    """Details of the model behind the API."""
    return client.model_info()


def choose_signal() -> None:
    """Sidebar controls. Every page uses the same choice."""
    samples = {path.stem[2:]: path for path in sorted(DEMO_DIR.glob("*.npz"))}
    with st.sidebar:
        choice = st.selectbox("Signal", [*samples, UPLOAD], key="choice")
        if choice == UPLOAD:
            if not samples:
                st.info("Run `make demo-data` to add sample signals.")
            signal = uploaded_signal()
        else:
            signal = load_sample(samples[choice])
            st.caption(f"{signal.source}. Motor load 3 HP, not used in training.")
        if st.button("Analyse again", icon=":material/refresh:"):
            diagnose.clear()
            served_model.clear()
    st.session_state["signal"] = signal


def uploaded_signal() -> Signal | None:
    """Read an uploaded file, or return None until there is a usable one."""
    file = st.file_uploader("Drive-end vibration in g", type=["mat", "csv"])
    fs = st.number_input("Sampling rate (Hz)", 1, 200_000, 12_000)
    rpm = st.number_input("Shaft speed (RPM)", 1.0, 10_000.0, 1750.0)
    if file is None:
        return None
    try:
        samples, file_rpm = read_upload(file.name, file.getvalue())
    except ValueError as error:
        st.error(f"Could not read the file: {error}")
        return None
    if file_rpm and file_rpm != rpm:
        st.caption(f"The file states {file_rpm:g} RPM, but the value above is used.")
    return Signal(file.name, samples, int(fs), float(rpm), "Uploaded file")


def current() -> tuple[Signal, dict, datetime]:
    """The chosen signal and its diagnosis. Without one, explain why and stop the page."""
    signal = st.session_state.get("signal")
    if signal is None:
        st.info("Choose a signal or upload a file in the sidebar.")
        st.stop()
    try:
        result, when = diagnose(signal.samples, signal.fs, signal.rpm)
    except client.ApiError as error:
        st.error(str(error), icon=":material/error:")
        st.stop()
    return signal, result, when


def banner(state: str, message: str) -> None:
    """Large state display: colour, icon and word together."""
    show, icon, word = STATES[state]
    show(f"## {icon} {word}\n{message}")


def clock(when: datetime) -> str:
    """Time of day where the viewer is. The server may run on UTC, as it does in Docker."""
    zone = st.context.timezone
    return f"{when.astimezone(ZoneInfo(zone) if zone else None):%H:%M:%S}"


def pretty(label: str) -> str:
    """``inner_race`` becomes ``Inner race``."""
    return label.replace("_", " ").capitalize()


def status() -> None:
    """Current state, diagnosis and what to do."""
    st.title("Machine status")
    signal, result, when = current()
    alert = result["alert"]
    # The banner already shows the state as a word.
    message = alert["message"].removeprefix(f"{alert['state'].capitalize()}: ")
    banner(alert["state"], message[:1].upper() + message[1:])

    healthy = alert["state"] == "normal"
    confidence = alert["confidence"]
    if healthy:
        confidence = float(np.mean([w["probabilities"]["normal"] for w in result["windows"]]))
    columns = st.columns(4)
    columns[0].metric("Condition", "Healthy" if healthy else pretty(alert["fault_type"]))
    columns[1].metric("Model confidence", f"{confidence:.0%}")
    columns[2].metric("Signal length", f"{signal.samples.size / signal.fs:.1f} s")
    columns[3].metric("Last updated", clock(when))

    if not healthy:
        left, right = st.columns(2)
        left.subheader("What to do")
        left.write(alert["action"])
        right.subheader("Physical evidence")
        right.write(alert["evidence"])
    for note in result["notes"]:
        st.caption(note)

    st.subheader("Envelope peaks at each defect frequency")
    rows = [
        {
            "Defect": item["defect"],
            "Expected (Hz)": round(item["expected_hz"], 1),
            "Peak found (Hz)": round(item["found_hz"], 1),
            "Times the background": round(item["strength"], 1),
            "Clear peak": "Yes" if item["clear"] else "No",
        }
        for item in result["evidence"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "BPFI points to the inner race, BPFO to the outer race and 2xBSF to a ball. Ball faults "
        "often show no clear peak. Confidence is the model's own estimate, and it can be high even "
        "when the fault type is wrong."
    )


def explorer() -> None:
    """Envelope spectrum, waveform and spectrum."""
    st.title("Signal explorer")
    signal, _, _ = current()
    rate = CONFIG.signal.fs_hz
    conditioned = condition(signal.samples, signal.fs, CONFIG.signal)
    st.caption(
        f"{signal.name}, {signal.rpm:g} RPM. Shown as the model receives it: {rate / 1000:g} kHz, "
        f"low-passed at {CONFIG.signal.lowpass_pass_hz / 1000:g} kHz."
    )

    st.subheader("Envelope spectrum")
    st.write("A damaged part is struck at a steady rate, so it shows a peak at its own frequency.")
    st.caption("Calculated from the whole signal.")
    found = defect_frequencies(signal.rpm, CONFIG.bearing)
    centres = {"BPFI": found.bpfi, "BPFO": found.bpfo, "2xBSF": 2 * found.bsf}
    names = {"BPFI": "BPFI: inner race", "BPFO": "BPFO: outer race", "2xBSF": "2xBSF: ball"}
    shown = st.pills(
        "Marked frequencies",
        list(centres),
        selection_mode="multi",
        default=list(centres),
        format_func=names.get,
    )
    settings = CONFIG.envelope
    highest = 1.1 * settings.harmonics * max(centres.values())
    segment = min(conditioned.size, 32_768)
    freqs, relative = envelope_over_background(
        conditioned, rate, settings.band_hz, highest, segment
    )
    markers = {name: centre for name, centre in centres.items() if name in shown}
    st.plotly_chart(charts.envelope(freqs, relative, markers, settings.harmonics), theme=None)

    latest_start = max(conditioned.size / rate - VIEW_SECONDS, 0.01)
    start = st.slider("Part shown below, starting at (s)", 0.0, latest_start, 0.0, 0.05)
    first = int(start * rate)
    part = conditioned[first : first + int(VIEW_SECONDS * rate)]
    left, right = st.columns(2)
    with left:
        st.subheader("Waveform")
        t = (first + np.arange(part.size)) / rate
        hover = "%{x:.3f} s: %{y:.2f} g"
        st.plotly_chart(charts.line(t, part, "Time (s)", "Acceleration (g)", hover), theme=None)
    with right:
        st.subheader("Spectrum")
        freqs, amplitude = amplitude_spectrum(part, rate)
        keep = freqs <= CONFIG.signal.lowpass_stop_hz
        hover = "%{x:.0f} Hz: %{y:.3f} g"
        figure = charts.line(freqs[keep], amplitude[keep], "Frequency (Hz)", "Amplitude (g)", hover)
        st.plotly_chart(figure, theme=None)


def live() -> None:
    """Replay a recording one window at a time."""
    st.title("Live monitoring")
    signal, result, _ = current()
    try:
        alerts = served_model()["alerts"]
    except client.ApiError as error:
        st.error(str(error), icon=":material/error:")
        st.stop()
    windows = result["windows"]
    st.caption(
        "Simulated: the recording is replayed window by window, as if it were arriving now. An "
        f"alarm needs {alerts['alarm_windows']} of the last {alerts['history_windows']} windows at "
        f"{alerts['alarm_at']:g} or more."
    )
    memory = st.session_state
    identity = (signal.name, signal.fs, signal.rpm, len(windows))
    if memory.get("live_signal") != identity:
        memory.update(live_signal=identity, live_position=0, live_playing=False)

    def toggle() -> None:
        if not memory["live_playing"] and memory["live_position"] >= len(windows):
            memory["live_position"] = 0
        memory["live_playing"] = not memory["live_playing"]

    def reset() -> None:
        memory.update(live_position=0, live_playing=False)

    playing = memory["live_playing"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.button("Pause" if playing else "Start", type="primary", on_click=toggle, key="toggle")
        st.button("Reset", on_click=reset)
        speed = st.segmented_control(
            "Speed", [1, 2, 4], default=2, required=True, format_func=lambda times: f"{times}x"
        )

    # Windows do not overlap, so each lasts as long as the gap between two starts.
    window_s = windows[1]["start_s"] if len(windows) > 1 else signal.samples.size / signal.fs

    @st.fragment(run_every=window_s / speed if playing else None)
    def replay() -> None:
        if memory["live_playing"]:
            memory["live_position"] += 1
            if memory["live_position"] >= len(windows):
                memory.update(live_position=len(windows), live_playing=False)
                st.rerun()
        seen = windows[: memory["live_position"]]
        if not seen:
            st.info("Press Start to begin.")
            return
        latest = seen[-1]
        now = latest["start_s"] + window_s
        banner(latest["state"], f"At {now:.1f} s, fault probability is {latest['p_fault']:.2f}.")
        figure = charts.timeline(seen, len(windows) * window_s, window_s, alerts)
        st.plotly_chart(figure, theme=None, key="timeline")
        st.subheader("State changes")
        st.dataframe(state_changes(seen, window_s), hide_index=True)

    replay()


def state_changes(windows: list[dict], window_s: float) -> pd.DataFrame:
    """The first state, then one row for each change."""
    rows, previous = [], None
    for window in windows:
        if window["state"] != previous:
            rows.append(
                {
                    "Time": f"{window['start_s'] + window_s:.1f} s",
                    "State": STATES[window["state"]][2],
                    "Window looks like": pretty(window["predicted"]),
                }
            )
            previous = window["state"]
    return pd.DataFrame(rows)


def report() -> None:
    """Test results. Every number is read from ``results/``."""
    st.title("Model report")
    table = pd.read_csv(RESULTS / "comparison.csv").set_index("model")
    frozen = json.loads((PROJECT_ROOT / "configs" / "final_models.json").read_text("utf-8"))
    latency = json.loads((RESULTS / "latency.json").read_text("utf-8"))
    chosen = next(name for name, key in MODEL_IDS.items() if key == frozen["final_model"])
    short = {name: name.split(" ", 1)[1] for name in table.index}
    final = table.loc[chosen]

    st.write(
        f"The served model is **{short[chosen].lower()}**, trained at 0, 1 and 2 HP and tested "
        "once at 3 HP."
    )
    tiles = st.columns(4)
    tiles[0].metric("Macro-F1, new load", f"{final['test_new_load']:.3f}")
    tiles[1].metric("Macro-F1, new load and size", f"{final['test_new_size']:.3f}")
    tiles[2].metric("False alarms, new load", f"{final['test_false_alarm_rate']:.1%}")
    tiles[3].metric("API time, 95th percentile", f"{latency['through_api']['p95_ms']:.1f} ms")
    st.caption(
        "The 3 HP test has 14 recordings, one of them healthy, and the same damaged bearings seem "
        f"to appear at every load. Timed on {latency['hardware']['processor']}."
    )

    st.subheader("Models on the 3 HP test")
    names = {"test_new_load": "New load", "test_new_size": "New load and fault size"}
    scores = table.loc[list(MODEL_IDS), list(names)].rename(index=short, columns=names)
    st.plotly_chart(charts.model_scores(scores), theme=None)
    st.caption(
        "The model was chosen before this test, on 0, 1 and 2 HP only, so a higher score here does "
        "not change the choice."
    )
    columns = {
        "cv_new_load": "New load, cross-validation",
        "test_new_load": "New load, 3 HP",
        "test_new_size": "New load and size, 3 HP",
        "lolo_mean": "Leave one load out, mean",
        "lolo_std": "Leave one load out, std",
        "test_10class": "10 classes, 3 HP",
        "test_fault_vs_normal": "Fault or normal, 3 HP",
        "test_recording_accuracy": "Recordings correct, 3 HP",
    }
    shown = table[list(columns)].rename(index=short, columns=columns).reset_index(names="Model")
    formats = {name: st.column_config.NumberColumn(format="%.3f") for name in columns.values()}
    st.dataframe(shown, hide_index=True, column_config=formats, placeholder="-")

    st.subheader("Confusion matrix")
    left, right = st.columns(2)
    options = list(MODEL_IDS)
    model = left.selectbox("Model", options, options.index(chosen), format_func=short.get)
    tests = {"New load": "", "New load and fault size": "_new_size"}
    test = right.segmented_control("Test", list(tests), default="New load", required=True)
    path = RESULTS / "final" / f"confusion_{MODEL_IDS[model]}{tests[test]}.csv"
    st.plotly_chart(charts.confusion(pd.read_csv(path, index_col=0)), theme=None)
    st.caption("Number of windows, and share of the actual condition.")


ABOUT = """
This system reads vibration from a motor's drive-end bearing. It says whether the bearing is healthy
or has an inner-race, ball or outer-race fault.

#### What it does not do
- It does not predict when a bearing will fail. The faults in the data were made on purpose.
- It does not detect imbalance or misalignment. The data has no such recordings.
- Its states are not ISO 10816/20816 severity zones.

#### Limits
- It was trained and tested on one test rig with a few damaged bearings.
- It usually detects a fault of an unseen size, but often names the wrong part.
- There are few healthy recordings, so the true false alarm rate is uncertain.

#### How it works
1. The signal is resampled to 12 kHz, low-passed and cut into 0.34 s windows.
2. Each window is described by its shape, its spectrum and the strength of its envelope at the
   bearing's defect frequencies.
3. Logistic regression turns that into a probability for each condition.
4. Several high windows are needed before an alarm is raised.

#### Origin
It extends a MATLAB course project by a team of four, *Vibration Signal Analysis for Fault Detection
in Rotating Machinery*. The data is from the Case Western Reserve University Bearing Data Center.
"""


def about() -> None:
    """Scope and limits."""
    st.title("About")
    st.markdown(ABOUT)
    try:
        st.caption(f"Served model: {served_model()['model_version']}")
    except client.ApiError as error:
        st.caption(str(error))
