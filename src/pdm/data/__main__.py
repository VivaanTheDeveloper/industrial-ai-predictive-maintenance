"""Command line entry point: ``python -m pdm.data fetch`` or ``python -m pdm.data build``."""

import argparse
import logging
import sys

from pdm.config import PROJECT_ROOT, load_config
from pdm.data.cwru_tables import fetch_entries
from pdm.data.download import download_file
from pdm.data.manifest import build_manifest, raw_path, read_manifest, verify_recordings


def main() -> int:
    """Run the requested data stage and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["fetch", "build"],
        help="fetch: download and verify the manifest's files. "
        "build: recreate the manifest from the official tables.",
    )
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config()
    raw_dir = PROJECT_ROOT / config.paths.raw
    manifest_path = PROJECT_ROOT / config.paths.manifest
    sensor = config.signal.sensor

    if stage == "build":
        entries = fetch_entries(config.dataset.fault_sizes_in)
        manifest = build_manifest(entries, raw_dir, sensor)
        manifest.to_csv(manifest_path, index=False, lineterminator="\n")
        print(f"Wrote {len(manifest)} recordings to {manifest_path}")
        return 0

    manifest = read_manifest(manifest_path)
    for row in manifest.itertuples():
        download_file(row.source_url, raw_path(raw_dir, row.file_id), row.sha256)
    problems = verify_recordings(manifest, raw_dir, sensor)
    for problem in problems:
        print(f"PROBLEM {problem}")
    print(f"Checked {len(manifest)} recordings: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
