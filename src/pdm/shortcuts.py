"""Check that a model cannot cheat: ``python -m pdm.shortcuts``.

A shortcut is anything that predicts the label without describing the bearing, such as the
sampling rate. These checks use the training loads only.
"""

import json
import logging
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from pdm.config import PROJECT_ROOT, Config, SplitsConfig, load_config
from pdm.data.manifest import load_conditioned, load_signal, read_manifest
from pdm.dsp.spectrum import welch_psd
from pdm.features.build import read_table, table_path
from pdm.splits import cv_splits

# With four classes, guessing scores about 0.25 or less.
MAX_METADATA_F1 = 0.40
# The low-pass removes 80 dB, a factor of 1e8 in power.
MAX_TOP_BAND_SHARE = 1e-7


def metadata_f1(table: pd.DataFrame, columns: list[str], config: SplitsConfig, seed: int) -> float:
    """Mean cross-validated macro-F1 of a model that sees only ``columns``."""
    scores = []
    for split in cv_splits(table, config):
        train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
        model = RandomForestClassifier(100, class_weight="balanced", random_state=seed)
        model.fit(train[columns], train["label"])
        predicted = model.predict(evaluation[columns])
        scores.append(f1_score(evaluation["label"], predicted, average="macro"))
    return float(np.mean(scores))


def top_band_share(signal: np.ndarray, fs: float, above_hz: float) -> float:
    """Fraction of a signal's power above ``above_hz``, ignoring any constant offset."""
    freqs, psd = welch_psd(signal, fs, 2048)
    return float(psd[freqs >= above_hz].sum() / psd[freqs > 0].sum())


def run_checks(table: pd.DataFrame, manifest: pd.DataFrame, config: Config) -> dict:
    """Run every shortcut check and report values next to their limits."""
    raw_dir = PROJECT_ROOT / config.paths.raw
    settings = config.signal
    table = table.merge(
        manifest[["file_id", "fs", "n_samples"]].rename(
            columns={"file_id": "recording_id", "fs": "original_fs", "n_samples": "original_length"}
        ),
        on="recording_id",
    )
    rows = []
    for _, row in manifest[manifest["load_hp"].isin(config.splits.train_loads_hp)].iterrows():
        before = load_signal(row, raw_dir, settings.sensor, settings.fs_hz)
        after = load_conditioned(row, raw_dir, settings)
        rows.append(
            {
                "is_normal": row["label"] == "normal",
                "share_before": top_band_share(before, settings.fs_hz, settings.lowpass_stop_hz),
                "share_after": top_band_share(after, settings.fs_hz, settings.lowpass_stop_hz),
                "offset_before": abs(before.mean()),
                "offset_after": abs(after.mean()),
            }
        )
    signals = pd.DataFrame(rows)
    visible = metadata_f1(table, ["rpm", "fs"], config.splits, config.seed)
    original = metadata_f1(
        table, ["rpm", "original_fs", "original_length"], config.splits, config.seed
    )
    checks = {
        "metadata_macro_f1": {"value": round(visible, 3), "limit": MAX_METADATA_F1},
        "max_power_share_above_lowpass": {
            "value": float(f"{signals['share_after'].max():.2g}"),
            "limit": MAX_TOP_BAND_SHARE,
        },
        "max_offset_g": {"value": float(f"{signals['offset_after'].max():.2g}"), "limit": 1e-4},
    }
    for check in checks.values():
        check["passed"] = check["value"] <= check["limit"]
    normal, fault = signals[signals["is_normal"]], signals[~signals["is_normal"]]
    return {
        "loads_hp": list(config.splits.train_loads_hp),
        "checks": checks,
        "before_conditioning": {
            "original_file_metadata_macro_f1": round(original, 3),
            "normal_power_share_above_lowpass_min": float(f"{normal['share_before'].min():.2g}"),
            "fault_power_share_above_lowpass_max": float(f"{fault['share_before'].max():.2g}"),
            "normal_offset_g_min": round(float(normal["offset_before"].min()), 4),
            "fault_offset_g_median": round(float(fault["offset_before"].median()), 4),
        },
    }


def main() -> int:
    """Run the checks, save them, and return a non-zero code if any failed."""
    logging.basicConfig(level=logging.ERROR)
    config = load_config()
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest)
    report = run_checks(read_table(table_path(config)), manifest, config)
    path = PROJECT_ROOT / config.paths.results / "shortcut_checks.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0 if all(check["passed"] for check in report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
