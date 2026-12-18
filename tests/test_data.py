import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from pdm.config import PROJECT_ROOT, load_config
from pdm.data import download
from pdm.data.cwru_tables import TableEntry, parse_table
from pdm.data.load import load_mat
from pdm.data.manifest import describe, read_manifest, verify_recordings
from pdm.data.rate_check import compute_spectrum, detect_rate, estimate_rpm
from pdm.data.resample import resample_to

TABLE = """<table><tr><td>Fault Diameter</td><td>Load</td></tr>
<tr><td>0.007"</td><td>{load}</td><td>1772</td>
<td><a href="https://x/files/106.mat">IR007_1</a></td>
<td><a href="https://x/files/131.mat">OR007@6_1</a></td><td>*</td></tr></table>"""


def shaft_signal(fs: int, rpm: float = 1750, seconds: float = 5) -> np.ndarray:
    t = np.arange(int(fs * seconds)) / fs
    noise = np.random.default_rng(0).normal(0, 0.1, t.size)
    return noise + sum(0.1 * np.sin(2 * np.pi * h * rpm / 60 * t + h) for h in range(1, 9))


def test_parse_table_reads_names_links_and_row_values():
    inner, outer = parse_table(TABLE.format(load=1))
    assert (inner.file_id, inner.label, inner.fault_size_in) == (106, "inner_race", 0.007)
    assert (outer.label, outer.or_position, outer.load_hp) == ("outer_race", 6, 1)
    assert outer.rpm_nominal == 1772


def test_parse_table_rejects_name_that_disagrees_with_its_row():
    with pytest.raises(ValueError, match="name says load 1"):
        parse_table(TABLE.format(load=2))


def test_load_ignores_a_second_recording_in_the_same_file(tmp_path):
    # Mirrors 99.mat, which lists recording 98's variables before its own.
    path = tmp_path / "99.mat"
    savemat(path, {"X098_DE_time": np.zeros((50, 1)), "X099_DE_time": np.ones((60, 1))})
    recording = load_mat(path, 99)
    assert recording.signal.shape == (60,)
    assert recording.signal.all()
    assert recording.rpm is None


def test_load_rejects_missing_channel_and_nan(tmp_path):
    path = tmp_path / "105.mat"
    savemat(path, {"X105_DE_time": np.array([1.0, np.nan]), "X105RPM": 1797})
    with pytest.raises(ValueError, match="NaN"):
        load_mat(path, 105)
    with pytest.raises(ValueError, match="no variable X105_FE_time"):
        load_mat(path, 105, "FE")


def test_resample_keeps_band_and_removes_what_would_alias():
    t = np.arange(48_000) / 48_000
    kept = resample_to(np.sin(2 * np.pi * 1000 * t), 48_000, 12_000)
    removed = resample_to(np.sin(2 * np.pi * 8000 * t), 48_000, 12_000)
    assert kept.size == 12_000
    middle = slice(500, -500)
    assert kept[middle].std() == pytest.approx(1 / np.sqrt(2), rel=0.01)
    assert removed[middle].std() < 0.01


@pytest.mark.parametrize("fs", [12_000, 48_000])
def test_rate_and_speed_are_recovered_from_the_signal(fs):
    spectrum = compute_spectrum(shaft_signal(fs, rpm=1750))
    assert detect_rate(spectrum, rpm_guess=1760)[0] == fs
    assert estimate_rpm(spectrum, 1760, fs) == pytest.approx(1750, abs=2)


def test_download_verifies_checksum_and_skips_good_copy(tmp_path):
    source = tmp_path / "source.mat"
    source.write_bytes(b"data")
    digest = download.sha256_of(source)
    target = tmp_path / "raw" / "1.mat"
    assert download.download_file(source.as_uri(), target, digest)
    assert not download.download_file(source.as_uri(), target, digest)
    target.write_bytes(b"corrupt")
    assert download.download_file(source.as_uri(), target, digest)
    assert target.read_bytes() == b"data"


def test_failed_download_leaves_no_file(tmp_path):
    source = tmp_path / "source.mat"
    source.write_bytes(b"data")
    target = tmp_path / "1.mat"
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        download.download_file(source.as_uri(), target, "0" * 64, attempts=2, backoff_s=0)
    assert list(tmp_path.iterdir()) == [source]


def test_verify_reports_wrong_rate_length_and_missing_file(tmp_path):
    path = tmp_path / "105.mat"
    savemat(path, {"X105_DE_time": shaft_signal(12_000), "X105RPM": 1750})
    good = {
        "file_id": 105,
        "sha256": download.sha256_of(path),
        "n_samples": 60_000,
        "fs": 12_000,
        "rpm": 1750,
        "rpm_source": "file",
    }
    assert verify_recordings(pd.DataFrame([good]), tmp_path, "DE") == []
    bad = pd.DataFrame([good | {"fs": 48_000, "n_samples": 1}, good | {"file_id": 106}])
    problems = " ".join(verify_recordings(bad, tmp_path, "DE"))
    assert "looks like 12000 Hz" in problems
    assert "60000 samples" in problems
    assert "106.mat: missing" in problems


@pytest.mark.parametrize(
    ("recorded", "rpm", "source"),
    [(1750, 1750, "file"), (None, 1752, "nominal"), (1770, 1750, "signal")],
)
def test_describe_uses_signal_speed_only_when_the_listed_one_is_wrong(
    tmp_path, recorded, rpm, source
):
    contents = {"X105_DE_time": shaft_signal(12_000, rpm=1750)}
    savemat(tmp_path / "105.mat", contents | ({"X105RPM": recorded} if recorded else {}))
    entry = TableEntry(105, "IR007_2", "inner_race", 0.007, None, 2, 1752, "https://x/105.mat")
    row = describe(entry, tmp_path, "DE")
    assert row["rpm"] == pytest.approx(rpm, abs=1)
    assert row["rpm_source"] == source
    assert row["fs"] == 12_000


def test_committed_manifest_is_complete():
    manifest = read_manifest(PROJECT_ROOT / load_config().paths.manifest)
    per_load = manifest.groupby(["load_hp", "label"]).size().unstack()
    assert len(manifest) == 56
    assert (per_load[["normal", "inner_race", "ball", "outer_race"]] == [1, 3, 3, 7]).all().all()
    assert manifest["file_id"].is_unique
    assert manifest["sha256"].is_unique
    corrected = manifest[manifest["rpm_source"] == "signal"]
    assert corrected[["file_id", "rpm"]].to_numpy().tolist() == [[158, 1797]]
    # Normal is 48 kHz and everything else 12 kHz; see data/README.md.
    assert ((manifest["fs"] == 48_000) == (manifest["label"] == "normal")).all()
