"""Scores quoted in the documentation must match the files in ``results/``, and links must work."""

import json
import re

import pytest

from pdm.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
DOCUMENTS = [
    *PROJECT_ROOT.glob("*.md"),
    *(PROJECT_ROOT / "docs").glob("*.md"),
    PROJECT_ROOT / "data" / "README.md",
    PROJECT_ROOT / "models" / "model_card.md",
]
SERVED = "B1 Logistic regression"
FINAL_TABLES = ("new_load", "new_size")


def cells(line: str) -> list[str]:
    return [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]


def read_table(path) -> dict[str, dict[str, str]]:
    """Rows of a Markdown table in ``results/``, keyed by model."""
    header, _, *rows = path.read_text(encoding="utf-8").strip().splitlines()
    return {cells(row)[0]: dict(zip(cells(header), cells(row), strict=True)) for row in rows}


def rows_under(path, heading: str) -> dict[str, list[str]]:
    """Rows of the first Markdown table after a heading, keyed by their first cell."""
    text = path.read_text(encoding="utf-8").split(heading, 1)[1]
    table = re.search(r"(?:^\|.*\n)+", text, re.MULTILINE).group()
    return {cells(row)[0]: cells(row)[1:] for row in table.splitlines()[2:]}


def test_readme_results_match():
    comparison = read_table(RESULTS / "comparison.md")
    names = {
        "Logistic regression (served)": SERVED,
        "Random forest": "M1 Random forest",
        "XGBoost": "M2 XGBoost",
        "1D CNN on raw signal": "M3 1D CNN",
        "Always the most frequent class": "B1 Most frequent class",
    }
    quoted = rows_under(PROJECT_ROOT / "README.md", "## Results")
    assert quoted.keys() == names.keys()
    for name, model in names.items():
        row = comparison[model]
        lolo = f"{row['lolo_mean']} ± {row['lolo_std']}"
        assert quoted[name] == [row["test_new_load"], row["test_new_size"], lolo]


def test_model_card_matches():
    tables = [read_table(RESULTS / "final" / f"{name}.md")[SERVED] for name in FINAL_TABLES]
    quoted = rows_under(PROJECT_ROOT / "models" / "model_card.md", "## Performance at 3 HP")
    for label, column in {
        "Macro-F1": "macro_f1_mean",
        "False alarms (healthy windows called faulty)": "false_alarm_rate",
        "Missed faults (faulty windows called healthy)": "missed_fault_rate",
        "Recall: ball": "recall_ball",
        "Recall: inner race": "recall_inner_race",
        "Recall: outer race": "recall_outer_race",
        "Recall: healthy": "recall_normal",
    }.items():
        assert quoted[label] == [table[column] for table in tables]
    for table, text in zip(
        tables, quoted["Recordings named correctly by majority vote"], strict=True
    ):
        correct, total = (int(number) for number in text.split(" of "))
        assert str(total) == table["recordings"]
        assert correct / total == pytest.approx(float(table["recording_accuracy"]), abs=6e-4)


def test_latency_matches():
    latency = json.loads((RESULTS / "latency.json").read_text(encoding="utf-8"))
    quoted = rows_under(PROJECT_ROOT / "README.md", "one window long.")
    for label, key in {
        "Features and model": "features_and_model",
        "Request to the API": "through_api",
    }.items():
        times = latency[key]
        assert quoted[label] == [f"{times['p50_ms']:.1f} ms", f"{times['p95_ms']:.1f} ms"]


def test_resume_bullets_match():
    scores = read_table(RESULTS / "comparison.md")[SERVED]
    p95 = json.loads((RESULTS / "latency.json").read_text(encoding="utf-8"))["through_api"][
        "p95_ms"
    ]
    text = (PROJECT_ROOT / "docs" / "resume_bullet.md").read_text(encoding="utf-8")
    bullets = re.findall(r"(?:^> .*\n)+", text, re.MULTILINE)
    assert len(bullets) == 2
    for bullet in bullets:
        assert f"{scores['test_new_load']} macro-F1" in bullet
        assert f"{p95:.1f} ms" in bullet
    assert f"{scores['test_new_size']} on unseen fault sizes" in bullets[0]
    assert f"{float(scores['test_false_alarm_rate']):.1%} false alarms" in bullets[1]


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_links_point_to_files_that_exist(document):
    text = document.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)#\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    missing = [
        link
        for link in links
        if not link.startswith("http") and not (document.parent / link).exists()
    ]
    assert not missing
