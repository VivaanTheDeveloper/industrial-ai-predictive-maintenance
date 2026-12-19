"""Put every model side by side: ``python -m pdm.models.compare``.

Only reads tables that tuning and the final test already wrote, so it can be run again at any time.
"""

from pathlib import Path

import pandas as pd

from pdm.config import PROJECT_ROOT, load_config
from pdm.models.freeze import TITLES
from pdm.report import save_table


def compare(results: Path) -> pd.DataFrame:
    """Cross-validation scores, 3 HP test scores and the gap between them.

    A positive gap means the model did worse on 3 HP than cross-validation suggested. Scores that a
    model cannot have are left empty: B0 only separates fault from Normal.
    """

    def read(path: str) -> pd.DataFrame:
        return pd.read_csv(results / path).set_index("model")

    # Tuned models come from the finalists; the dummy was never tuned, so it keeps its first score.
    columns = ["new_load_macro_f1", "new_size_macro_f1"]
    cv = read("tuning/finalists.csv")[columns].combine_first(read("cv/comparison.csv")[columns])
    test = {name: read(f"final/{name}.csv") for name in ("new_load", "new_size", "lolo")}
    two_way = read("final/fault_vs_normal.csv")
    table = pd.DataFrame(
        {
            "cv_new_load": cv["new_load_macro_f1"],
            "test_new_load": test["new_load"]["macro_f1_mean"],
            "cv_new_size": cv["new_size_macro_f1"],
            "test_new_size": test["new_size"]["macro_f1_mean"],
            "lolo_mean": test["lolo"]["macro_f1_mean"],
            "lolo_std": test["lolo"]["macro_f1_std"],
            "test_10class": read("final/ten_class.csv")["macro_f1_mean"],
            "test_fault_vs_normal": two_way["macro_f1_mean"],
            "test_false_alarm_rate": two_way["false_alarm_rate"],
            "test_missed_fault_rate": two_way["missed_fault_rate"],
            "test_recording_accuracy": test["new_load"]["recording_accuracy"],
        }
    )
    table.insert(2, "gap_new_load", table["cv_new_load"] - table["test_new_load"])
    order = [title for title in TITLES.values() if title in table.index]
    return table.loc[order].reset_index(names="model")


def main() -> None:
    """Write ``results/comparison.csv`` and ``results/comparison.md``."""
    results = PROJECT_ROOT / load_config().paths.results
    print(save_table(compare(results), results / "comparison"))


if __name__ == "__main__":
    main()
