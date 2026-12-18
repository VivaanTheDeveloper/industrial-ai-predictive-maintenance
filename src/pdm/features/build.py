"""Turn recordings into the feature table: ``python -m pdm.features.build``."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.data.manifest import load_conditioned, read_manifest
from pdm.features.envelope_features import defect_strengths
from pdm.features.freq_domain import freq_features
from pdm.features.time_domain import time_features
from pdm.segment import extract_windows, window_starts

logger = logging.getLogger(__name__)

METADATA = [
    "recording_id",
    "label",
    "label10",
    "fault_size_in",
    "or_position",
    "load_hp",
    "rpm",
    "fs",
    "start_idx",
    "use_for_training",
    "use_for_evaluation",
]


def compute_features(windows: np.ndarray, rpm: float, config: Config) -> pd.DataFrame:
    """Compute every model input for a batch of windows from one recording.

    Training and the API both call this, so a feature cannot be computed two different ways.

    Args:
        windows: Conditioned windows, shape (n_windows, size).
        rpm: Shaft speed.
        config: Project configuration.

    Returns:
        One row per window, with columns in a fixed order.
    """
    fs = config.signal.fs_hz
    return pd.DataFrame(
        time_features(windows)
        | freq_features(windows, fs, rpm, config.features.band_edges_hz)
        | defect_strengths(windows, fs, rpm, config.bearing, config.envelope)
    )


def feature_names(table: pd.DataFrame) -> list[str]:
    """Model input columns: everything that is not metadata."""
    return [column for column in table.columns if column not in METADATA]


def ten_class_label(row: pd.Series) -> str:
    """Label for the 10-class task, or an empty string if the recording is not part of it."""
    if row["label"] == "normal":
        return "normal"
    if row["label"] == "outer_race" and row["or_position"] != 6:
        return ""
    return f"{row['label']}_{round(row['fault_size_in'] * 1000):03d}"


def recording_table(signal: np.ndarray, row: pd.Series, config: Config) -> pd.DataFrame:
    """Metadata and features for every window of one conditioned recording.

    Overlapping windows give more training examples, but in evaluation they would count the same
    evidence twice. Each window is therefore flagged for where it may be used.
    """
    settings = config.segmentation
    train = window_starts(signal.size, settings.window_samples, settings.train_overlap)
    evaluation = window_starts(signal.size, settings.window_samples, settings.eval_overlap)
    starts = np.union1d(train, evaluation)
    metadata = pd.DataFrame(
        {
            "recording_id": row["file_id"],
            "label": row["label"],
            "label10": ten_class_label(row),
            "fault_size_in": row["fault_size_in"],
            "or_position": row["or_position"],
            "load_hp": row["load_hp"],
            "rpm": row["rpm"],
            "fs": config.signal.fs_hz,
            "start_idx": starts,
            "use_for_training": np.isin(starts, train),
            "use_for_evaluation": np.isin(starts, evaluation),
        }
    )
    windows = extract_windows(signal, starts, settings.window_samples)
    return pd.concat([metadata, compute_features(windows, row["rpm"], config)], axis=1)


def build_table(manifest: pd.DataFrame, raw_dir: Path, config: Config) -> pd.DataFrame:
    """Build the feature table for every recording in the manifest."""
    parts = [
        recording_table(load_conditioned(row, raw_dir, config.signal), row, config)
        for _, row in manifest.iterrows()
    ]
    table = pd.concat(parts, ignore_index=True)
    values = table[feature_names(table)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("feature table contains NaN or infinity")
    return table


def load_windows(
    table: pd.DataFrame, manifest: pd.DataFrame, raw_dir: Path, config: Config
) -> np.ndarray:
    """Load the raw window behind each row of the feature table, in the same order.

    The CNN uses these, so it sees exactly the windows the feature-table models see.
    """
    size = config.segmentation.window_samples
    rows = manifest.set_index("file_id", drop=False)
    windows = np.empty((len(table), size), dtype=np.float32)
    for recording_id, positions in table.groupby("recording_id").indices.items():
        signal = load_conditioned(rows.loc[recording_id], raw_dir, config.signal)
        starts = table["start_idx"].to_numpy()[positions]
        windows[positions] = extract_windows(signal, starts, size)
    return windows


def read_table(path: Path) -> pd.DataFrame:
    """Read a saved feature table."""
    table = pd.read_csv(path, dtype={"or_position": "Int64"})
    return table.fillna({"label10": ""})


def table_path(config: Config) -> Path:
    """Where the feature table is saved."""
    return PROJECT_ROOT / config.paths.processed / "features.csv"


def main() -> None:
    """Build and save the feature table."""
    logging.basicConfig(level=logging.ERROR)
    config = load_config()
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest)
    table = build_table(manifest, PROJECT_ROOT / config.paths.raw, config)
    path = table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Wrote {len(table)} windows x {len(feature_names(table))} features to {path}")
    counts = table.groupby("label")[["use_for_training", "use_for_evaluation"]].sum()
    print(counts.to_string())


if __name__ == "__main__":
    main()
