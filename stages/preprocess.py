"""
stages/preprocess.py — Stage 2: Audio preprocessing.

Cleans raw WAV files to meet model input requirements:
16 kHz, mono, trimmed silence, peak-normalised loudness.

Processing steps per file:
  1. Load with librosa at 16 kHz mono
  2. Trim leading/trailing silence
  3. Peak-normalise to −3 dBFS
  4. Save as 16-bit PCM WAV via soundfile
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf

from config import cfg
from utils.audio_utils import get_audio_info, validate_wav
from utils.file_utils import output_exists
from utils.logger import get_logger

logger = get_logger("preprocess")


@dataclass
class PreprocessResult:
    """Result of preprocessing a single audio file."""

    source_path: Path
    output_path: Path
    original_duration: float
    trimmed_duration: float
    skipped: bool
    error: Optional[str]


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------


def _trim_silence(
    audio: np.ndarray, sr: int, top_db: float
) -> tuple[np.ndarray, int, int]:
    """Trim leading and trailing silence from an audio signal.

    Args:
        audio: 1-D audio array.
        sr: Sample rate.
        top_db: Threshold in dB below reference to consider as silence.

    Returns:
        Tuple of (trimmed_audio, samples_trimmed_start, samples_trimmed_end).
    """
    trimmed, trim_indices = librosa.effects.trim(audio, top_db=top_db)
    start_idx = trim_indices[0]
    end_idx = len(audio) - trim_indices[1]
    return trimmed, start_idx, end_idx


def _peak_normalise(audio: np.ndarray, target_dbfs: float = -3.0) -> tuple[np.ndarray, float, float]:
    """Peak-normalise audio to a target dBFS level.

    Args:
        audio: 1-D audio array.
        target_dbfs: Target peak level in dBFS (default −3).

    Returns:
        Tuple of (normalised_audio, peak_before, peak_after).
    """
    peak_before = float(np.max(np.abs(audio)))
    target_peak = 10 ** (target_dbfs / 20)
    normalised = audio / (peak_before + 1e-8) * target_peak
    peak_after = float(np.max(np.abs(normalised)))
    return normalised, peak_before, peak_after


def preprocess_file(source_path: Path, output_path: Path) -> PreprocessResult:
    """Preprocess a single WAV file.

    Loads the file, trims silence, peak-normalises, and saves as
    16-bit PCM WAV at 16 kHz mono.

    Args:
        source_path: Path to the raw input WAV.
        output_path: Path to write the processed WAV.

    Returns:
        A :class:`PreprocessResult` with processing metrics.
    """
    sr = cfg.audio.target_sample_rate
    # silence_threshold_db is stored as a negative value (e.g. -40),
    # librosa.effects.trim expects a positive top_db
    top_db = abs(cfg.audio.silence_threshold_db)

    try:
        # --- Step 1: Load ---
        audio, loaded_sr = librosa.load(str(source_path), sr=sr, mono=True)
        original_duration = float(len(audio)) / sr

        # --- Step 2: Trim silence ---
        trimmed_audio, start_trimmed, end_trimmed = _trim_silence(
            audio, sr, top_db
        )
        trimmed_duration = float(len(trimmed_audio)) / sr
        start_trimmed_secs = float(start_trimmed) / sr
        end_trimmed_secs = float(end_trimmed) / sr

        # --- Step 3: Peak normalise ---
        normalised_audio, peak_before, peak_after = _peak_normalise(
            trimmed_audio
        )

        # --- Step 4: Save ---
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), normalised_audio, sr, subtype="PCM_16")

        file_size = output_path.stat().st_size

        # --- Log metrics ---
        logger.info(
            "Preprocessed: %s | orig=%.2fs → trimmed=%.2fs "
            "(−%.2fs start, −%.2fs end) | peak: %.4f → %.4f | "
            "output: %s (%d bytes)",
            source_path.name,
            original_duration,
            trimmed_duration,
            start_trimmed_secs,
            end_trimmed_secs,
            peak_before,
            peak_after,
            output_path.name,
            file_size,
        )

        return PreprocessResult(
            source_path=source_path,
            output_path=output_path,
            original_duration=original_duration,
            trimmed_duration=trimmed_duration,
            skipped=False,
            error=None,
        )

    except Exception as exc:
        error_msg = f"Failed to preprocess {source_path.name}: {exc}"
        logger.error(error_msg)
        return PreprocessResult(
            source_path=source_path,
            output_path=output_path,
            original_duration=0.0,
            trimmed_duration=0.0,
            skipped=False,
            error=error_msg,
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run() -> List[PreprocessResult]:
    """Execute the preprocessing stage on all files in data/raw/.

    Skips files that already have a corresponding output in
    data/processed/.

    Returns:
        A list of :class:`PreprocessResult` for each file.
    """
    raw_dir = Path(cfg.paths.raw_dir)
    processed_dir = Path(cfg.paths.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(raw_dir.glob("*.wav"))
    if not wav_files:
        logger.warning("No WAV files found in %s. Nothing to preprocess.", raw_dir)
        return []

    logger.info("Found %d WAV file(s) in %s", len(wav_files), raw_dir)

    results: List[PreprocessResult] = []
    for idx, source in enumerate(wav_files, 1):
        out_path = processed_dir / f"{source.stem}.wav"

        # --- Idempotency check ---
        if output_exists(out_path):
            logger.info(
                "━━━ [%d/%d] Skipping (already processed): %s",
                idx,
                len(wav_files),
                source.name,
            )
            # Get duration from existing file for the result
            try:
                info = get_audio_info(out_path)
                trimmed_dur = float(info["duration"])
            except Exception:
                trimmed_dur = 0.0

            results.append(
                PreprocessResult(
                    source_path=source,
                    output_path=out_path,
                    original_duration=0.0,
                    trimmed_duration=trimmed_dur,
                    skipped=True,
                    error=None,
                )
            )
            continue

        logger.info(
            "━━━ [%d/%d] Preprocessing: %s", idx, len(wav_files), source.name
        )
        result = preprocess_file(source, out_path)
        results.append(result)

        if result.error:
            logger.error("  ✘ Failed: %s", result.error)
        else:
            logger.info("  ✔ Done: %s", out_path.name)

    # --- Summary ---
    succeeded = sum(1 for r in results if not r.error and not r.skipped)
    failed = sum(1 for r in results if r.error)
    skipped = sum(1 for r in results if r.skipped)
    logger.info(
        "Preprocessing complete: %d succeeded, %d failed, %d skipped",
        succeeded,
        failed,
        skipped,
    )

    return results
