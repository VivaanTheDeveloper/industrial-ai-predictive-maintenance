"""Write result tables and figures."""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from pdm.evaluate import confusion

if TYPE_CHECKING:  # avoids loading PyTorch just to write a table
    from pdm.models.cnn1d import History

INK, MUTED = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])


def to_markdown(table: pd.DataFrame) -> str:
    """Format a table as Markdown: fractions to three decimals, missing values as a dash."""

    def text(value: object) -> str:
        if pd.isna(value):
            return "-"
        if isinstance(value, float):
            # Round the printed number, not its binary form, so 0.4815 from a CSV gives 0.482.
            return str(Decimal(repr(float(value))).quantize(Decimal("0.001"), ROUND_HALF_UP))
        return str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(text, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def save_table(table: pd.DataFrame, path: Path, decimals: int = 4) -> str:
    """Save ``path.csv`` and ``path.md``, and return the Markdown.

    Use more ``decimals`` if the CSV is read again, so numbers are not rounded twice.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(decimals).to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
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


def save_training_curves(histories: dict[str, "History"], path: Path) -> None:
    """Save loss per epoch for each fold, as CSV and as one small plot per fold.

    The dotted line marks the epoch that was kept. If the inner-check loss climbed while the
    training loss kept falling, the network would be memorising its training windows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(3.6 * len(histories), 3.4), layout="constrained")
    axes = np.atleast_1d(figure.subplots(1, len(histories), sharey=True))
    frames = []
    for ax, (name, history) in zip(axes, histories.items(), strict=True):
        epochs = np.arange(1, len(history.train_loss) + 1)
        ax.plot(epochs, history.train_loss, color="#257de0", lw=2, label="Training")
        ax.plot(epochs, history.inner_loss, color="#f47230", lw=2, label="Inner check")
        best = int(np.argmin(history.inner_loss)) + 1
        ax.axvline(best, color=MUTED, lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"{name}, kept {best} epochs", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        frames.append(
            pd.DataFrame(
                {
                    "fold": name,
                    "epoch": epochs,
                    "train_loss": history.train_loss,
                    "inner_loss": history.inner_loss,
                }
            )
        )
    axes[0].set_ylabel("Loss (log scale)", color=MUTED)
    axes[0].legend(frameon=False, labelcolor=INK)
    curves = pd.concat(frames)
    curves.round(5).to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
    figure.savefig(path.with_suffix(".png"), dpi=130)
