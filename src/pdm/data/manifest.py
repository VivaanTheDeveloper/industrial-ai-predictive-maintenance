"""Build, read and verify ``data/manifest.csv``, the list of recordings the project uses."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config import SignalConfig
from pdm.data.cwru_tables import TableEntry
from pdm.data.download import download_file, sha256_of
from pdm.data.load import load_mat
from pdm.data.rate_check import compute_spectrum, detect_rate, estimate_rpm
from pdm.data.resample import resample_to
from pdm.dsp.conditioning import condition

logger = logging.getLogger(__name__)

COLUMNS = [
    "file_id",
    "name",
    "label",
    "fault_size_in",
    "or_position",
    "load_hp",
    "rpm",
    "rpm_source",
    "rpm_estimated",
    "fs",
    "n_samples",
    "size_bytes",
    "sha256",
    "source_url",
    "notes",
]
# Estimated and recorded speeds agree within 2 RPM on every file except 158.
RPM_TOLERANCE = 5.0


def raw_path(raw_dir: Path, file_id: int) -> Path:
    """Local path of a raw recording."""
    return raw_dir / f"{file_id}.mat"


def describe(entry: TableEntry, raw_dir: Path, sensor: str) -> dict:
    """Measure one downloaded file and return its manifest row."""
    path = raw_path(raw_dir, entry.file_id)
    recording = load_mat(path, entry.file_id, sensor)
    rpm = recording.rpm if recording.rpm is not None else float(entry.rpm_nominal)
    spectrum = compute_spectrum(recording.signal)
    fs, _ = detect_rate(spectrum, rpm)
    estimated = estimate_rpm(spectrum, rpm, fs)

    source, note = "file", ""
    if recording.rpm is None:
        source, note = "nominal", "no RPM in file; nominal speed used"
    if abs(estimated - rpm) > RPM_TOLERANCE:
        # Defect frequencies scale with speed, so a wrong RPM would point features at the wrong
        # part of the spectrum. Trust the signal over the hand-recorded value.
        source, note = "signal", f"listed as {rpm:.0f} RPM but signal implies {estimated:.0f}"
        rpm = estimated
    return {
        "file_id": entry.file_id,
        "name": entry.name,
        "label": entry.label,
        "fault_size_in": entry.fault_size_in,
        "or_position": entry.or_position,
        "load_hp": entry.load_hp,
        "rpm": round(rpm),
        "rpm_source": source,
        "rpm_estimated": round(estimated, 1),
        "fs": fs,
        "n_samples": recording.signal.size,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "source_url": entry.source_url,
        "notes": note,
    }


def build_manifest(entries: list[TableEntry], raw_dir: Path, sensor: str) -> pd.DataFrame:
    """Download every listed recording and measure it."""
    for entry in entries:
        download_file(entry.source_url, raw_path(raw_dir, entry.file_id))
    rows = [describe(entry, raw_dir, sensor) for entry in entries]
    manifest = pd.DataFrame(rows, columns=COLUMNS).sort_values("file_id", ignore_index=True)
    manifest["or_position"] = manifest["or_position"].astype("Int64")
    return manifest


def read_manifest(path: Path) -> pd.DataFrame:
    """Read the manifest with stable column types."""
    return pd.read_csv(path, dtype={"or_position": "Int64"}, keep_default_na=True).fillna(
        {"notes": ""}
    )


def verify_recordings(manifest: pd.DataFrame, raw_dir: Path, sensor: str) -> list[str]:
    """Check raw files against the manifest: checksum, length, sampling rate and RPM.

    Returns:
        One message per problem; empty if everything matches.
    """
    problems = []
    for row in manifest.itertuples():
        path = raw_path(raw_dir, row.file_id)
        if not path.exists():
            problems.append(f"{path.name}: missing")
            continue
        if sha256_of(path) != row.sha256:
            problems.append(f"{path.name}: checksum differs from manifest")
            continue
        recording = load_mat(path, row.file_id, sensor)
        if recording.signal.size != row.n_samples:
            problems.append(f"{path.name}: {recording.signal.size} samples, not {row.n_samples}")
        fs, ratio = detect_rate(compute_spectrum(recording.signal), row.rpm)
        if fs != row.fs:
            problems.append(f"{path.name}: signal looks like {fs} Hz, not {row.fs} ({ratio:.1f})")
        if row.rpm_source == "file" and recording.rpm != row.rpm:
            problems.append(f"{path.name}: RPM is {recording.rpm}, not {row.rpm}")
    return problems


def load_signal(row: pd.Series, raw_dir: Path, sensor: str, fs_out: int) -> np.ndarray:
    """Load a manifest recording at the common rate, otherwise unprocessed. For inspection only."""
    file_id = int(row["file_id"])
    recording = load_mat(raw_path(raw_dir, file_id), file_id, sensor)
    return resample_to(recording.signal, int(row["fs"]), fs_out)


def load_conditioned(row: pd.Series, raw_dir: Path, settings: SignalConfig) -> np.ndarray:
    """Load a manifest recording ready for features or models. Use this for all modelling."""
    file_id = int(row["file_id"])
    recording = load_mat(raw_path(raw_dir, file_id), file_id, settings.sensor)
    return condition(recording.signal, int(row["fs"]), settings)
