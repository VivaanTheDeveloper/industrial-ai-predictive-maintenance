"""Feature sets compared in tuning."""

import numpy as np
import pandas as pd

from pdm.features.build import feature_names

# Harmonics that summarise each defect. Damage on a ball strikes both races, so 2 x BSF is used.
HARMONICS = {
    "bpfi": ["bpfi_h1", "bpfi_h2", "bpfi_h3"],
    "bpfo": ["bpfo_h1", "bpfo_h2", "bpfo_h3"],
    "ball": ["bsf2_h1", "bsf2_h2", "bsf2_h3"],
}
PAIRS = [("bpfi", "bpfo"), ("bpfi", "ball"), ("bpfo", "ball")]
# These grow with the amplitude in g, so they change with fault size and sensor mounting.
LEVEL_FEATURES = ["rms", "peak", "peak_to_peak", "shaft_1x", "shaft_2x", "shaft_3x"]


def add_relative_features(table: pd.DataFrame) -> pd.DataFrame:
    """Add features that compare the defect frequencies with each other.

    A bigger fault makes every defect peak stronger, so a limit learned on one fault size can be
    wrong for another. Which defect is strongest should depend less on size. Logarithms make "twice
    as strong" and "half as strong" equally far from zero.
    """
    strength = {name: np.log(table[columns]).mean(axis=1) for name, columns in HARMONICS.items()}
    first = {name: np.log(table[columns[0]]) for name, columns in HARMONICS.items()}
    extra = {}
    for a, b in PAIRS:
        extra[f"rel_{a}_{b}"] = strength[a] - strength[b]
        extra[f"rel_{a}_{b}_h1"] = first[a] - first[b]
    return table.assign(**extra)


def feature_set(table: pd.DataFrame, name: str) -> list[str]:
    """Columns of a named feature set.

    Args:
        table: Output of ``add_relative_features``.
        name: ``base`` (the M4 features), ``relative`` (base plus comparisons) or ``level_free``
            (relative without anything that depends on overall loudness).

    Raises:
        ValueError: If the name is unknown.
    """
    everything = feature_names(table)
    if name == "base":
        return [column for column in everything if not column.startswith("rel_")]
    if name == "relative":
        return everything
    if name == "level_free":
        return [column for column in everything if column not in LEVEL_FEATURES]
    raise ValueError(f"unknown feature set {name!r}")


FEATURE_SETS = ("base", "relative", "level_free")
