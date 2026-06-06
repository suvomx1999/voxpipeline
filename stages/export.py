"""
stages/export.py — Stage 5: Structured output & manifest generation.

Aggregates all per-segment JSONs into a master manifest (JSON + CSV)
and produces a human-readable run report. Fully implemented in Step 6.
"""

from __future__ import annotations

from utils.logger import get_logger

logger = get_logger("export")


def run() -> None:
    """Execute the export stage — build manifest and run report.

    Reads tagged JSONs from ``data/tagged/`` and segment metadata from
    ``data/diarized/``, merges them, and writes to ``data/output/``.
    """
    logger.info("Stage 5 (export) — not yet implemented. Run Step 6 first.")
