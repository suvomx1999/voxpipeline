"""
utils/file_utils.py — Idempotency helpers and hash checks.

Provides utilities to avoid redundant processing by checking whether
output artefacts already exist, and computing deterministic file hashes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger("file_utils")


def file_hash(path: Path, algorithm: str = "sha256", chunk_size: int = 8192) -> str:
    """Compute the hex-digest hash of a file.

    Args:
        path: File to hash.
        algorithm: Hash algorithm name (default ``sha256``).
        chunk_size: Read buffer size in bytes.

    Returns:
        Hex-encoded hash string.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def output_exists(output_path: Path) -> bool:
    """Return *True* if *output_path* exists and is non-empty.

    Also logs a DEBUG message when skipping.

    Args:
        output_path: Expected output file.

    Returns:
        ``True`` if the file already exists and its size is > 0.
    """
    if output_path.exists() and output_path.stat().st_size > 0:
        logger.debug("Output already exists, skipping: %s", output_path)
        return True
    return False


def find_file_with_id(directory: Path, identifier: str) -> Optional[Path]:
    """Search *directory* for a file whose name contains *identifier*.

    Useful for idempotent download checks — e.g. checking if a YouTube
    video ID is already present in ``data/raw/``.

    Args:
        directory: Directory to scan.
        identifier: Substring to look for in file stems.

    Returns:
        The first matching :class:`Path`, or ``None``.
    """
    if not directory.exists():
        return None
    for child in directory.iterdir():
        if child.is_file() and identifier in child.stem:
            logger.debug("Found existing file for id '%s': %s", identifier, child)
            return child
    return None


def append_failed(filepath: Path, failed_file: str) -> None:
    """Append *failed_file* to a ``failed_files.txt`` list.

    Creates the file if it does not exist.

    Args:
        filepath: Path to the ``failed_files.txt`` file.
        failed_file: Entry to append (one line).
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as fh:
        fh.write(f"{failed_file}\n")
    logger.warning("Recorded failed file: %s", failed_file)
