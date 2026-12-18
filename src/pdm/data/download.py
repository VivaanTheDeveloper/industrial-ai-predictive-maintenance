"""Download recordings with retries, and verify them by size and SHA-256."""

import hashlib
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

from pdm.data.cwru_tables import USER_AGENT

logger = logging.getLogger(__name__)


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_file(
    url: str,
    destination: Path,
    expected_sha256: str | None = None,
    attempts: int = 4,
    backoff_s: float = 2.0,
) -> bool:
    """Download one file unless a good copy is already present.

    Data is written to a ``.part`` file and renamed only once complete and verified, so an
    interrupted download can never be mistaken for a finished one.

    Args:
        url: Source address.
        destination: Where to save the file.
        expected_sha256: Known digest. Without it, only the size is checked.
        attempts: Tries before giving up.
        backoff_s: Wait before the first retry; doubles each time.

    Returns:
        True if the file was downloaded, False if an existing copy was kept.

    Raises:
        RuntimeError: If every attempt failed.
    """
    if destination.exists():
        if expected_sha256 is None or sha256_of(destination) == expected_sha256:
            logger.info("%s: already present", destination.name)
            return False
        logger.warning("%s: checksum mismatch, downloading again", destination.name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                expected_size = response.headers.get("Content-Length")
                with partial.open("wb") as file:
                    while chunk := response.read(1 << 16):
                        file.write(chunk)
            size = partial.stat().st_size
            if expected_size is not None and size != int(expected_size):
                raise OSError(f"got {size} bytes, expected {expected_size}")
            digest = sha256_of(partial)
            if expected_sha256 is not None and digest != expected_sha256:
                raise OSError(f"checksum is {digest}, expected {expected_sha256}")
            partial.replace(destination)
            logger.info("%s: %d bytes, sha256 %s", destination.name, size, digest[:12])
            return True
        except (OSError, urllib.error.URLError) as error:
            logger.warning("%s: attempt %d/%d failed: %s", url, attempt, attempts, error)
            partial.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(backoff_s * 2 ** (attempt - 1))
    raise RuntimeError(f"could not download {url} after {attempts} attempts")
