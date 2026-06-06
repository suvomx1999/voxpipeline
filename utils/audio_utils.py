"""
utils/audio_utils.py — Shared audio helpers for VoxPipeline.

Provides functions to inspect and validate WAV files used across
preprocessing, diarization, and tagging stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import soundfile as sf

from config import cfg
from utils.logger import get_logger

logger = get_logger("audio_utils")


def get_audio_info(path: Path) -> Dict[str, object]:
    """Return metadata about an audio file.

    Args:
        path: Path to the audio file.

    Returns:
        A dict with keys:
        ``sample_rate``, ``channels``, ``duration``, ``frames``,
        ``subtype`` (bit-depth descriptor), ``file_size_bytes``.
    """
    info = sf.info(str(path))
    return {
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration": info.duration,
        "frames": info.frames,
        "subtype": info.subtype,
        "file_size_bytes": path.stat().st_size,
    }


def validate_wav(path: Path) -> bool:
    """Return *True* only if *path* is a readable 16 kHz mono WAV.

    Checks:
    * File exists and is readable by *soundfile*.
    * Sample rate equals ``cfg.audio.target_sample_rate`` (16 000).
    * Channel count equals ``cfg.audio.target_channels`` (1).

    Args:
        path: Path to the WAV file.

    Returns:
        ``True`` if all checks pass, ``False`` otherwise.
    """
    try:
        info = sf.info(str(path))
    except Exception as exc:
        logger.warning("Cannot read audio file %s: %s", path, exc)
        return False

    if info.samplerate != cfg.audio.target_sample_rate:
        logger.debug(
            "Sample-rate mismatch for %s: got %d, expected %d",
            path,
            info.samplerate,
            cfg.audio.target_sample_rate,
        )
        return False

    if info.channels != cfg.audio.target_channels:
        logger.debug(
            "Channel mismatch for %s: got %d, expected %d",
            path,
            info.channels,
            cfg.audio.target_channels,
        )
        return False

    return True
