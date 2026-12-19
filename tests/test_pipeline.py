"""Run every stage, from raw files to saved models, on a small synthetic copy of the dataset.

The unit tests check the parts. This checks that the stages still fit together, and that the final
test stays protected, without needing the CWRU download.
"""

import json
import logging
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import FS, RPM, make_signal
from scipy.io import savemat

import pdm.config
from pdm import alert_study, demo, shortcuts
from pdm.alerts import State
from pdm.data.manifest import COLUMNS
from pdm.features import build
from pdm.inference import Diagnoser, default_model_dir
from pdm.models import (
    compare,
    cross_validate,
    cross_validate_cnn,
    final_test,
    freeze,
    train,
    tune,
)

TUNED = ("logistic_regression", "random_forest")
SMALL_MODELS = {
    "random_forest": {"n_estimators": 10},
    "xgboost": {"n_estimators": 5},
    "cnn": {"max_epochs": 2},
}


def write_dataset(root) -> None:
    """One recording per condition and load, like CWRU: Normal at 48 kHz, faults at 12 kHz."""
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    kinds = [("Normal", "normal", 0.0, None)]
    for size in (0.007, 0.014, 0.021):
        code = f"{round(size * 1000):03d}"
        kinds += [
            (f"IR{code}", "inner_race", size, None),
            (f"B{code}", "ball", size, None),
            (f"OR{code}@6", "outer_race", size, 6),
        ]
    rows, file_id = [], 1
    for load in range(4):
        for name, label, size, position in kinds:
            fs = 48_000 if label == "normal" else FS
            signal = make_signal(label, seed=file_id, seconds=1.5, fs=fs) * (1 + 50 * size)
            prefix = f"X{file_id:03d}"
            savemat(
                raw / f"{file_id}.mat",
                {f"{prefix}_DE_time": signal[:, None], f"{prefix}RPM": [[RPM]]},
            )
            row = dict.fromkeys(COLUMNS, "") | {
                "file_id": file_id,
                "name": f"{name}_{load}",
                "label": label,
                "fault_size_in": size,
                "or_position": position,
                "load_hp": load,
                "rpm": RPM,
                "fs": fs,
                "n_samples": signal.size,
                "notes": "synthetic",
            }
            rows.append(row)
            file_id += 1
    pd.DataFrame(rows).to_csv(root / "data" / "manifest.csv", index=False)


def write_config(root) -> None:
    """The real settings with much smaller models."""
    settings = yaml.safe_load(pdm.config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for model_id, params in SMALL_MODELS.items():
        settings["models"][model_id] |= params
    (root / "configs").mkdir()
    (root / "configs" / "default.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")


def call(main, *arguments: str):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["stage", *arguments])
        return main()


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project folder on which every stage has been run in order."""
    root = tmp_path_factory.mktemp("project")
    (root / "results").mkdir()
    write_dataset(root)
    write_config(root)
    config = pdm.config.load_config(root / "configs" / "default.yaml")
    replaced = {
        "PROJECT_ROOT": root,
        "FINAL_MODELS": root / "configs" / "final_models.json",
        "load_config": lambda: config,
        "TUNED": TUNED,
        "TRIALS": 2,
        "ABLATION_SEEDS": 1,
        "SHUFFLES": 3,
        "SEEDS": 1,
        "git_commit": lambda: "0123456789",
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, module in list(sys.modules.items()):
            if name.startswith("pdm."):
                for attribute, value in replaced.items():
                    if hasattr(module, attribute):
                        patch.setattr(module, attribute, value)
        patch.setattr(sys, "argv", ["stage"])
        tune.load_data.cache_clear()
        build.main()
        assert shortcuts.main() == 0
        cross_validate.main()
        cross_validate_cnn.main()
        tune.main()
        freeze.main()
        call(final_test.main, "--rehearse")
        assert not (root / "results" / "final").exists()
        call(final_test.main, "--use-test-set")
        compare.main()
        train.main()
        call(alert_study.main)
        call(alert_study.main, "--test")
        demo.main()
        yield root
    tune.load_data.cache_clear()
    logging.getLogger().handlers.clear()


def test_synthetic_faults_are_learned(project):
    scores = pd.read_csv(project / "results" / "comparison.csv").set_index("model")
    assert scores.loc["B1 Logistic regression", "test_new_load"] > 0.9
    assert scores.loc["B1 Most frequent class", "test_new_load"] < 0.3
    shuffled = json.loads((project / "results" / "tuning" / "label_shuffle.json").read_text())
    assert shuffled["shuffled_macro_f1_mean"] < shuffled["real_macro_f1"] - 0.3


def loads_in(project, folder: str) -> set[int]:
    manifest = pd.read_csv(project / "data" / "manifest.csv").set_index("file_id")
    files = list((project / folder).glob("predictions_*.csv"))
    assert len(files) == len(TUNED)
    used = pd.concat([pd.read_csv(file) for file in files])["recording_id"]
    return set(manifest.loc[used.unique(), "load_hp"])


def test_each_run_scores_only_its_own_test_load(project):
    assert loads_in(project, "data/interim/final_test_rehearsal") == {2}
    assert loads_in(project, "results/final") == {3}


def test_the_test_set_cannot_be_used_again(project):
    before = (project / "results" / "final" / "new_load.csv").read_bytes()
    with pytest.raises(SystemExit):
        call(final_test.main, "--use-test-set")
    assert (project / "results" / "final" / "new_load.csv").read_bytes() == before


def test_saved_model_never_saw_the_test_load(project):
    manifest = pd.read_csv(project / "data" / "manifest.csv").set_index("file_id")
    for model_id in TUNED:
        path = project / "models" / model_id / "metadata.json"
        used = json.loads(path.read_text())["train_recordings"]
        assert set(manifest.loc[used, "load_hp"]) == {0, 1, 2}


def test_changed_model_is_not_saved_as_the_tested_one(project, monkeypatch):
    path = project / "results" / "final" / "predictions_logistic_regression.csv"
    recorded = pd.read_csv(path)
    recorded.loc[0, "predicted"] = "ball" if recorded.loc[0, "predicted"] != "ball" else "normal"
    original = path.read_bytes()
    recorded.to_csv(path, index=False)
    try:
        with pytest.raises(RuntimeError, match="does not repeat"):
            call(train.main, "logistic_regression")
    finally:
        path.write_bytes(original)


def test_demo_sample_can_be_diagnosed_with_the_saved_model(project):
    with np.load(project / "data" / "demo" / "2 Inner-race fault.npz") as sample:
        signal, fs, rpm = sample["signal"], int(sample["fs"]), float(sample["rpm"])
    result = Diagnoser(default_model_dir()).diagnose(signal, fs, rpm)
    assert result.alert.state is State.ALARM
    assert result.alert.fault_type == "inner_race"
