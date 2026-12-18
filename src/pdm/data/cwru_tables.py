"""Read the official CWRU download tables.

The recording list is parsed from the website rather than typed by hand, because the 12 kHz and
48 kHz tables list the same physical faults under different file numbers and are easy to mix up.
"""

import re
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

BASE_URL = "https://engineering.case.edu/bearingdatacenter"
NORMAL_PAGE = f"{BASE_URL}/normal-baseline-data"
FAULT_12K_DE_PAGE = f"{BASE_URL}/12k-drive-end-bearing-fault-data"
USER_AGENT = "Mozilla/5.0 (compatible; pdm-dataset-downloader)"

_LABELS = {"Normal": "normal", "IR": "inner_race", "B": "ball", "OR": "outer_race"}
_NAME = re.compile(r"^(?P<kind>Normal|IR|B|OR)(?P<size>\d{3})?(?:@(?P<clock>\d+))?_(?P<load>\d)$")


@dataclass(frozen=True)
class TableEntry:
    """One recording as listed on the CWRU website."""

    file_id: int
    name: str
    label: str
    fault_size_in: float
    or_position: int | None
    load_hp: int
    rpm_nominal: int
    source_url: str


class _RowParser(HTMLParser):
    """Collect each table row as its cell texts plus its links."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[list[str], list[tuple[str, str]]]] = []
        self._cells: list[str] = []
        self._links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._cells, self._links = [], []
        elif tag in ("td", "th"):
            self._cells.append("")
            self._in_cell = True
        elif tag == "a" and self._in_cell:
            self._href = dict(attrs).get("href")
            self._links.append((self._href or "", ""))

    def handle_endtag(self, tag: str) -> None:
        if tag == "tr":
            self.rows.append((self._cells, self._links))
        elif tag in ("td", "th"):
            self._in_cell = False
        elif tag == "a":
            self._href = None

    def handle_data(self, data: str) -> None:
        if not self._in_cell:
            return
        self._cells[-1] += data
        if self._href is not None:
            href, text = self._links[-1]
            self._links[-1] = (href, text + data)


def parse_table(html: str) -> list[TableEntry]:
    """Extract every ``.mat`` recording from a CWRU table page.

    The load is read twice, from the file name and from its table row, and must agree.

    Args:
        html: Page source.

    Returns:
        Recordings in page order.

    Raises:
        ValueError: If a name is not understood or disagrees with its table row.
    """
    parser = _RowParser()
    parser.feed(html)
    entries = []
    for cells, links in parser.rows:
        numbers = [int(c) for c in (cell.strip() for cell in cells) if c.isdigit()]
        for href, text in links:
            if not href.endswith(".mat"):
                continue
            name = text.strip()
            match = _NAME.match(name)
            if match is None:
                raise ValueError(f"unrecognised recording name {name!r} ({href})")
            load = int(match["load"])
            if len(numbers) != 2 or numbers[0] != load:
                raise ValueError(f"{name}: table row says {numbers}, name says load {load}")
            entries.append(
                TableEntry(
                    file_id=int(href.rsplit("/", 1)[-1].removesuffix(".mat")),
                    name=name,
                    label=_LABELS[match["kind"]],
                    fault_size_in=int(match["size"] or 0) / 1000,
                    or_position=int(match["clock"]) if match["clock"] else None,
                    load_hp=load,
                    rpm_nominal=numbers[1],
                    source_url=href,
                )
            )
    return entries


def fetch_entries(fault_sizes_in: tuple[float, ...]) -> list[TableEntry]:
    """Download both official tables and keep Normal plus the requested fault sizes."""
    entries = []
    for url in (NORMAL_PAGE, FAULT_12K_DE_PAGE):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            entries += parse_table(response.read().decode("utf-8"))
    return [e for e in entries if e.label == "normal" or e.fault_size_in in fault_sizes_in]
