"""
utils/logger.py — Centralised logging setup for VoxPipeline.

Provides :func:`get_logger` which returns a ``logging.Logger`` with:

* A :class:`StreamHandler` at **INFO** level (stdout).
* A :class:`FileHandler` at **DEBUG** level writing to ``logs/<name>.log``.

Usage::

    from utils.logger import get_logger
    logger = get_logger("acquire")
    logger.info("Downloading %s …", url)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from config import cfg


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a logger named *name*.

    The logger is configured with two handlers:

    * **StreamHandler** — writes INFO+ messages to *stdout*.
    * **FileHandler**   — writes DEBUG+ messages to
      ``<cfg.paths.logs_dir>/<name>.log``.

    If the log directory does not exist it is created automatically.

    Args:
        name: Logical name for the logger (typically the stage name).

    Returns:
        A configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(f"voxpipeline.{name}")

    # Avoid adding duplicate handlers when get_logger is called more than
    # once with the same name (e.g. during tests or re-imports).
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Stream (stdout) handler — INFO+ ---
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # --- File handler — DEBUG+ ---
    logs_dir = Path(cfg.paths.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(
        logs_dir / f"{name}.log",
        mode="a",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
