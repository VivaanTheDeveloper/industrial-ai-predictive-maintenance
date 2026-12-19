"""Read a signal from an uploaded file."""

import io
import re
from pathlib import PurePath

import numpy as np
import pandas as pd
from scipy.io import loadmat


def read_upload(filename: str, content: bytes) -> tuple[np.ndarray, float | None]:
    """Read one channel from a ``.mat`` or ``.csv`` file.

    Returns:
        The signal, and the shaft speed if the file states it.

    Raises:
        ValueError: If the file cannot be read or it is unclear which signal is meant.
    """
    name = PurePath(filename)
    if name.suffix.lower() == ".csv":
        return _read_csv(content), None
    if name.suffix.lower() == ".mat":
        return _read_mat(name.stem, content)
    raise ValueError("only .mat and .csv files are supported")


def _read_csv(content: bytes) -> np.ndarray:
    try:
        table = pd.read_csv(io.BytesIO(content), header=None, dtype=str)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("the .csv file could not be read") from error
    if table.shape[1] != 1:
        raise ValueError(f"the .csv file must have one column, found {table.shape[1]}")
    values = pd.to_numeric(table[0], errors="coerce").to_numpy(dtype=float)
    if np.isnan(values[:1]).all():  # a header
        values = values[1:]
    if values.size == 0 or np.isnan(values).any():
        raise ValueError("the .csv file contains values that are not numbers")
    return values


def _read_mat(stem: str, content: bytes) -> tuple[np.ndarray, float | None]:
    try:
        contents = loadmat(io.BytesIO(content))
    except Exception as error:  # SciPy raises many types for damaged files
        raise ValueError("the .mat file could not be read (v7.3 is not supported)") from error
    channels = {
        match[1]: value
        for key, value in contents.items()
        if (match := re.match(r"(.*)_DE_time$", key))
    }
    if len(channels) > 1:
        # 99.mat also holds recording 98, so the file name has to decide.
        wanted = f"X{stem.zfill(3)}"
        channels = {name: value for name, value in channels.items() if name == wanted}
    if len(channels) != 1:
        raise ValueError("expected exactly one drive-end signal, named like X097_DE_time")
    name, value = next(iter(channels.items()))
    if value.dtype.kind not in "fiu":
        raise ValueError(f"{name}_DE_time does not contain numbers")
    rpm = contents.get(f"{name}RPM")
    return value.astype(float).ravel(), None if rpm is None else float(np.ravel(rpm)[0])
