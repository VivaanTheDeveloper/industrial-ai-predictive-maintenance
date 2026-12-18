"""Write result tables and figures."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from pdm.evaluate import confusion

INK, MUTED = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])


def to_markdown(table: pd.DataFrame) -> str:
    """Format a table as Markdown, with fractions to three decimals."""

    def text(value: object) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(text, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def save_table(table: pd.DataFrame, path: Path) -> str:
    """Save ``path.csv`` and ``path.md``, and return the Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
    markdown = to_markdown(table)
    path.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8", newline="\n")
    return markdown


def save_confusion(predictions: pd.DataFrame, labels: list[str], path: Path, title: str) -> None:
    """Save a confusion matrix as CSV counts and as a PNG shaded by share of the true class."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = confusion(predictions, labels)
    counts.to_csv(path.with_suffix(".csv"), lineterminator="\n")
    share = counts.div(counts.sum(axis=1).clip(lower=1), axis=0).to_numpy()

    # Figure is used directly because pyplot opens a window toolkit, which is not thread-safe.
    figure = Figure(figsize=(5.6, 5), layout="constrained")
    ax = figure.subplots()
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(share):
        color = "white" if value > 0.45 else INK
        text = f"{value:.1%}\n{counts.iloc[i, j]}"
        ax.text(j, i, text, ha="center", va="center", color=color)
    names = [label.replace("_", " ").capitalize() for label in labels]
    ax.set_xticks(range(len(labels)), names)
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("Actual", color=MUTED)
    ax.set_title(title, loc="left", color=INK)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(len(labels) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="#e6e6e6", lw=1)
    ax.tick_params(which="minor", length=0)
    figure.savefig(path.with_suffix(".png"), dpi=130)
