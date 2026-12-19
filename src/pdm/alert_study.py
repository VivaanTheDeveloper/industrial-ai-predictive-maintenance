"""Measure how alert persistence trades speed against false alarms.

``python -m pdm.alert_study`` uses 0, 1 and 2 HP, which is where the alert settings were chosen.
``python -m pdm.alert_study --test`` reports the same numbers for 3 HP. Settings must not be changed
in response to the second one.

Each simulated run is a healthy recording followed by a faulty one at the same load, as if the fault
appeared suddenly. Every probability comes from a model that never saw either recording.
"""

import argparse
import json
from collections.abc import Iterator
from itertools import product

import numpy as np
import pandas as pd

from pdm.alerts import State, track
from pdm.config import PROJECT_ROOT, AlertsConfig, Config, load_config
from pdm.data.manifest import load_conditioned, read_manifest
from pdm.evaluate import NORMAL
from pdm.features.build import compute_features
from pdm.features.sets import add_relative_features, feature_set
from pdm.inference import DEFECT_OF, Diagnoser, default_model_dir
from pdm.models.classical import build_model
from pdm.models.freeze import FINAL_MODELS
from pdm.models.tune import load_data, with_window
from pdm.report import save_table
from pdm.splits import Split, cross_load_split, cv_splits, leave_one_fault_size_out

RULES = ((1, 1), (2, 3), (3, 5), (5, 8))  # alarm when n of the last m windows are high
KNOCK_HZ, KNOCK_DECAY_PER_S = 3000.0, 1230.0
# Multiples of the window's RMS. The model shrugs off 10; 30 was added so the effect is visible.
KNOCK_SIZES = (10, 30)


def knocked(windows: np.ndarray, fs: int, size: float) -> np.ndarray:
    """Add one simulated knock to the middle of each healthy window.

    CWRU contains no disturbances, so without this the benefit of persistence could not be seen. The
    knock is a decaying 3 kHz ring, as if something hit the machine once. ``size`` is its starting
    amplitude as a multiple of the window's RMS.
    """
    t = np.arange(round(0.01 * fs)) / fs
    ring = np.exp(-KNOCK_DECAY_PER_S * t) * np.sin(2 * np.pi * KNOCK_HZ * t)
    result = np.array(windows, dtype=float)
    middle = windows.shape[1] // 2
    level = result.std(axis=1, keepdims=True)
    result[:, middle : middle + t.size] += size * level * ring
    return result


def runs(
    table: pd.DataFrame, windows: np.ndarray, splits: list[Split], setting: dict, config: Config
) -> Iterator[dict]:
    """Fault probabilities for each simulated run."""
    features = feature_set(table, setting["features"])
    for split in splits:
        train, held_out = table.iloc[split.train], table.iloc[split.evaluation]
        model = build_model(config_model(), setting["params"], config.seed)
        model.fit(train[features], train["label"])
        normal_column = list(model.classes_).index(NORMAL)

        def p_fault(rows: pd.DataFrame, model=model, column=normal_column) -> np.ndarray:  # noqa: ANN001
            return 1 - model.predict_proba(rows[features])[:, column]

        is_normal = (held_out["label"] == NORMAL).to_numpy()
        healthy = held_out[is_normal]
        raw = windows[split.evaluation[is_normal]]
        rpm = float(healthy["rpm"].iloc[0])
        knock = {}
        for size in KNOCK_SIZES:
            disturbed = compute_features(knocked(raw, config.signal.fs_hz, size), rpm, config)
            knock[size] = p_fault(add_relative_features(disturbed))
        before = p_fault(healthy)
        for recording_id, faulty in held_out[~is_normal].groupby("recording_id"):
            yield {
                "split": split.name,
                "recording_id": recording_id,
                "healthy": before,
                "knock": knock,
                "faulty": p_fault(faulty),
            }


def config_model() -> str:
    """The chosen final model."""
    return json.loads(FINAL_MODELS.read_text(encoding="utf-8"))["final_model"]


def measure(all_runs: list[dict], alerts: AlertsConfig, window_s: float) -> dict[str, float]:
    """Delay, missed runs and false alarms for one alert setting."""
    delays, missed = [], 0
    for run in all_runs:
        states = track(np.concatenate([run["healthy"], run["faulty"]]), alerts)
        after = states[len(run["healthy"]) :]
        if State.ALARM in after:
            delays.append((after.index(State.ALARM) + 1) * window_s)
        else:
            missed += 1

    # Every run of a split shares its healthy recording, so count each split once.
    healthy = {run["split"]: run for run in all_runs}.values()
    false_alarms = sum(State.ALARM in track(run["healthy"], alerts) for run in healthy)
    # One knock per trial, at each position of the recording in turn.
    knock_alarms = {size: [] for size in KNOCK_SIZES}
    for run in healthy:
        for size, position in product(KNOCK_SIZES, range(len(run["healthy"]))):
            sequence = run["healthy"].copy()
            sequence[position] = run["knock"][size][position]
            knock_alarms[size].append(State.ALARM in track(sequence, alerts))
    return {
        "delay_median_s": float(np.median(delays)) if delays else float("nan"),
        "delay_worst_s": max(delays, default=float("nan")),
        "missed_runs": missed,
        "runs": len(all_runs),
        "healthy_runs_with_alarm": false_alarms,
        "healthy_runs": len(healthy),
        **{f"alarms_per_{size}x_knock": float(np.mean(a)) for size, a in knock_alarms.items()},
    }


def study(test: bool) -> pd.DataFrame:
    """Compare persistence rules on faults of known and of unseen size."""
    base = load_config()
    setting = json.loads(FINAL_MODELS.read_text(encoding="utf-8"))["models"][config_model()]
    config = with_window(base, setting["window"])
    table, windows = load_data(
        setting["window"], config.splits.loads_hp if test else config.splits.train_loads_hp
    )
    loads = [config.splits.test_load_hp] if test else config.splits.train_loads_hp
    groups = {
        "known size": [cross_load_split(table, config.splits)]
        if test
        else list(cv_splits(table, config.splits)),
        "unseen size": [
            split
            for load in loads
            for split in leave_one_fault_size_out(table, config.splits, load)
        ],
    }
    window_s = setting["window"] / config.signal.fs_hz
    rows = []
    for name, splits in groups.items():
        found = list(runs(table, windows, splits, setting, config))
        for count, history in RULES:
            alerts = config.alerts.model_copy(
                update={"alarm_windows": count, "history_windows": history}
            )
            label = f"{count} of {history}"
            rows.append({"faults": name, "rule": label} | measure(found, alerts, window_s))
    return pd.DataFrame(rows)


def evidence_table(config: Config) -> pd.DataFrame:
    """How clearly the envelope spectrum shows each fault in 1 s of signal, on 0, 1 and 2 HP.

    ``own`` is the peak at the fault's own defect frequency; ``other`` is the strongest peak at the
    frequency of a different defect. A useful limit lies between them.
    """
    diagnoser = Diagnoser(default_model_dir(), config)
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest)
    manifest = manifest[manifest["load_hp"].isin(config.splits.train_loads_hp)]
    second = config.signal.fs_hz
    rows = []
    for _, row in manifest.iterrows():
        signal = load_conditioned(row, PROJECT_ROOT / config.paths.raw, config.signal)
        found = {e.defect: e.strength for e in diagnoser.find_evidence(signal[:second], row["rpm"])}
        own = found.pop(DEFECT_OF.get(row["label"]), float("nan"))
        keys = {"label": row["label"], "fault_size_in": row["fault_size_in"]}
        rows.append(keys | {"own": own, "other": max(found.values())})
    groups = pd.DataFrame(rows).groupby(["label", "fault_size_in"])
    return groups.agg(
        recordings=("other", "size"),
        own_min=("own", "min"),
        own_max=("own", "max"),
        other_max=("other", "max"),
    ).reset_index()


def main() -> None:
    """Run the study and save its table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="report on 3 HP")
    test = parser.parse_args().test
    name = "persistence_3hp" if test else "persistence_0_to_2hp"
    results = PROJECT_ROOT / load_config().paths.results / "alerts"
    print(save_table(study(test), results / name))
    if not test:
        print(save_table(evidence_table(load_config()), results / "evidence_0_to_2hp"))


if __name__ == "__main__":
    main()
