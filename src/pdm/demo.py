"""Cut short sample signals for the dashboard: ``python -m pdm.demo``.

They come from 3 HP recordings, which the served model never saw in training. They are CWRU data, so
they stay out of git.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.data.load import load_mat
from pdm.data.manifest import raw_path, read_manifest
from pdm.data.resample import resample_to

SECONDS = 5
# Recording names in the manifest. Joined names are played one after the other.
SAMPLES = {
    "1 Healthy": ["Normal_3"],
    "2 Inner-race fault": ["IR007_3"],
    "3 Ball fault": ["B007_3"],
    "4 Outer-race fault": ["OR007@6_3"],
    "5 Outer-race fault without a clear peak": ["OR014@6_3"],
    "6 Healthy, then inner-race fault": ["Normal_3", "IR007_3"],
}


def make_sample(rows: list[pd.Series], raw_dir: Path, config: Config) -> dict[str, np.ndarray]:
    """First seconds of each recording, joined, with the speed of the last one.

    Signals are otherwise left as recorded, because the API does its own conditioning. The joined
    recordings were made at nearly the same speed, so using one speed for both is close enough.
    """
    fs = config.signal.fs_hz
    parts = []
    for row in rows:
        file_id = int(row["file_id"])
        recording = load_mat(raw_path(raw_dir, file_id), file_id, config.signal.sensor)
        parts.append(resample_to(recording.signal, int(row["fs"]), fs)[: SECONDS * fs])
    return {
        "signal": np.concatenate(parts).astype(np.float32),
        "fs": np.array(fs),
        "rpm": np.array(float(rows[-1]["rpm"])),
        "source": np.array(" + ".join(f"{row['file_id']}.mat ({row['name']})" for row in rows)),
    }


def main() -> None:
    """Write one ``.npz`` file per sample."""
    config = load_config()
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest).set_index("name", drop=False)
    folder = PROJECT_ROOT / config.paths.demo
    folder.mkdir(parents=True, exist_ok=True)
    for title, names in SAMPLES.items():
        rows = [manifest.loc[name] for name in names]
        sample = make_sample(rows, PROJECT_ROOT / config.paths.raw, config)
        np.savez_compressed(folder / f"{title}.npz", **sample)
        print(f"{title}: {sample['signal'].size / config.signal.fs_hz:.0f} s")


if __name__ == "__main__":
    main()
