"""Train and save the frozen models: ``python -m pdm.models.train [model ...]``.

Each model is trained exactly as in the final test: loads 0, 1 and 2 HP, first seed. It is not
retrained on all four loads, because then no score would describe the model that is served.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.features.sets import feature_set
from pdm.models.classical import build_model
from pdm.models.cnn1d import CNNClassifier
from pdm.models.freeze import FINAL_MODELS, TITLES
from pdm.models.tune import TUNED, load_data, with_window
from pdm.splits import cross_load_split


def fit(
    model_id: str, setting: dict[str, Any], table: pd.DataFrame, windows: np.ndarray, seed: int
) -> tuple[Any, list[str]]:
    """Fit one model, and return it with its feature names (none for the CNN)."""
    if model_id == "cnn":
        model = CNNClassifier(setting["params"], seed)
        return model.fit(windows, table["label"].to_numpy(), table["load_hp"].to_numpy()), []
    features = feature_set(table, setting["features"])
    return build_model(model_id, setting["params"], seed).fit(
        table[features], table["label"]
    ), features


def git_commit() -> str:
    """Commit the model was trained from, marked if there were uncommitted code changes."""

    def git(*arguments: str) -> str:
        command = ["git", *arguments]
        return subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    changed = git("status", "--porcelain", "--", "src", "configs", "uv.lock")
    return git("rev-parse", "HEAD") + ("-dirty" if changed else "")


def final_metrics(title: str, results: Path) -> dict[str, dict[str, float]]:
    """This model's rows from the final-test tables."""
    metrics = {}
    for name in ("new_load", "new_size", "lolo"):
        row = pd.read_csv(results / "final" / f"{name}.csv").set_index("model").loc[title]
        metrics[name] = row.to_dict()
    return metrics


def save(
    model_id: str, setting: dict[str, Any], config: Config, output: Path, results: Path
) -> None:
    """Train, save and reload one model, then check it against the recorded test predictions.

    Raises:
        RuntimeError: If the saved file does not repeat the test predictions exactly.
    """
    table, windows = load_data(setting["window"], tuple(config.splits.loads_hp))
    split = cross_load_split(table, config.splits)
    model, features = fit(
        model_id, setting, table.iloc[split.train], windows[split.train], config.seed
    )
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib", compress=3)

    saved = joblib.load(output / "model.joblib")
    evaluation = windows[split.evaluation]
    if features:
        evaluation = table.iloc[split.evaluation][features]
    recorded = pd.read_csv(results / "final" / f"predictions_{model_id}.csv")["predicted"]
    if not np.array_equal(saved.predict(evaluation), recorded.to_numpy()):
        raise RuntimeError(f"{model_id}: saved model does not repeat its test predictions")

    manifest = (PROJECT_ROOT / config.paths.manifest).read_bytes().replace(b"\r\n", b"\n")
    recordings = sorted(table.iloc[split.train]["recording_id"].unique().tolist())
    train_rpm = table.iloc[split.train]["rpm"]
    description = {
        "model_id": model_id,
        "setting": setting,
        "seed": config.seed,
        "classes": [str(label) for label in model.classes_],
        "features": features,
        "train_loads_hp": list(config.splits.train_loads_hp),
        "train_recordings": recordings,
        "train_rpm": [int(train_rpm.min()), int(train_rpm.max())],
        "train_windows": len(split.train),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "git_commit": git_commit(),
        "config": with_window(config, setting["window"]).model_dump(
            mode="json", exclude={"models", "paths", "alerts"}
        ),
        "test_metrics": final_metrics(TITLES[model_id], results),
    }
    text = json.dumps(description, indent=2) + "\n"
    (output / "metadata.json").write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    """Save the named models, or all of them."""
    config = load_config()
    frozen = json.loads(FINAL_MODELS.read_text(encoding="utf-8"))["models"]
    for model_id in sys.argv[1:] or TUNED:
        output = PROJECT_ROOT / config.paths.models / model_id
        save(model_id, frozen[model_id], config, output, PROJECT_ROOT / config.paths.results)
        size = (output / "model.joblib").stat().st_size / 1024
        print(f"{model_id}: {size:.0f} KB, repeats its test predictions", flush=True)


if __name__ == "__main__":
    main()
