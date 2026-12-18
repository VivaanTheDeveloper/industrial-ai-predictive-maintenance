"""Load CWRU ``.mat`` recordings."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Recording:
    """One sensor channel at its original sampling rate."""

    file_id: int
    signal: np.ndarray
    rpm: float | None


def load_mat(path: Path, file_id: int, sensor: str = "DE") -> Recording:
    """Load one channel from a CWRU file.

    The variable is chosen by file ID, not by taking the first ``*_DE_time``: ``99.mat`` also holds
    a copy of recording 98, so the first match would return the wrong recording and leak it.

    Args:
        path: The ``.mat`` file.
        file_id: CWRU file number.
        sensor: Channel: ``DE``, ``FE`` or ``BA``.

    Returns:
        The signal as a 1-D float array, and the recorded RPM if the file has one.

    Raises:
        ValueError: If the channel is missing or contains NaN or infinity.
    """
    contents = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    prefix = f"X{file_id:03d}"
    extra = sorted(k for k in contents if not k.startswith(prefix))
    if extra:
        logger.warning("%s: ignoring variables from outside this recording: %s", path.name, extra)

    key = f"{prefix}_{sensor}_time"
    if key not in contents:
        raise ValueError(f"{path.name}: no variable {key}; found {sorted(contents)}")
    signal = np.asarray(contents[key], dtype=np.float64).ravel()
    if not np.isfinite(signal).all():
        raise ValueError(f"{path.name}: {key} contains NaN or infinity")

    rpm = contents.get(f"{prefix}RPM")
    if rpm is None:
        logger.warning("%s: no RPM variable", path.name)
    return Recording(file_id, signal, None if rpm is None else float(np.asarray(rpm).ravel()[0]))
