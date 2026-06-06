"""
stages/tag_emotion.py — Stage 4: Emotion & speaking-style tagging.

Classifies each speech segment by emotion (model-based) and speaking
style (rule-based acoustics). Fully implemented in Step 5.
"""

from __future__ import annotations

from typing import List

from utils.logger import get_logger

logger = get_logger("tag_emotion")


def run() -> List[dict]:
    """Execute emotion and style tagging on diarized segments.

    Returns:
        A list of per-segment tag dictionaries.
    """
    logger.info("Stage 4 (tag_emotion) — not yet implemented. Run Step 5 first.")
    return []
