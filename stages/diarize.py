"""
stages/diarize.py — Stage 3: Speaker diarization.

Runs pyannote speaker diarization, produces RTTM files and
per-speaker segment WAVs. Fully implemented in Step 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from utils.logger import get_logger

logger = get_logger("diarize")


@dataclass
class SegmentRecord:
    """Metadata for a single speaker segment."""

    file_stem: str
    segment_index: int
    speaker_id: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    segment_wav_path: Path


def run() -> List[SegmentRecord]:
    """Execute the diarization stage on all files in data/processed/.

    Returns:
        A list of :class:`SegmentRecord` for every extracted segment.
    """
    logger.info("Stage 3 (diarize) — not yet implemented. Run Step 4 first.")
    return []
