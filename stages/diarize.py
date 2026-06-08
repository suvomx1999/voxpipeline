"""
stages/diarize.py — Stage 3: Speaker diarization.

Runs pyannote.audio's speaker diarization model on preprocessed WAV files,
produces RTTM files, and slices audio into per-speaker segment WAVs.

Processing steps per file:
  1. Run pyannote speaker-diarization-3.1
  2. Write RTTM annotation to data/diarized/<stem>.rttm
  3. Extract per-speaker audio segments to data/diarized/segments/
  4. Write segment metadata to data/diarized/<stem>_segments.json
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf

from config import cfg
from utils.file_utils import output_exists
from utils.logger import get_logger

logger = get_logger("diarize")

# ---------------------------------------------------------------------------
# Module-level model singleton
# ---------------------------------------------------------------------------

_pipeline_instance: Any = None


def _load_pipeline() -> Any:
    """Load the pyannote diarization pipeline (cached singleton).

    Requires the ``HF_TOKEN`` environment variable to be set with a valid
    HuggingFace token that has accepted the pyannote model license.

    Returns:
        A ``pyannote.audio.Pipeline`` instance.

    Raises:
        RuntimeError: If ``HF_TOKEN`` is not set.
        ImportError: If ``pyannote.audio`` is not installed.
    """
    global _pipeline_instance
    if _pipeline_instance is not None:
        return _pipeline_instance

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN environment variable is not set. "
            "To use pyannote diarization, you must:\n"
            "  1. Create a HuggingFace account at https://huggingface.co\n"
            "  2. Accept the model license at "
            "https://huggingface.co/pyannote/speaker-diarization-3.1\n"
            "  3. Generate an access token at "
            "https://huggingface.co/settings/tokens\n"
            "  4. Set the token: export HF_TOKEN='hf_your_token_here'"
        )

    try:
        from pyannote.audio import Pipeline as PyannotePipeline
    except ImportError as exc:
        raise ImportError(
            "pyannote.audio is not installed. "
            "Install with: pip install pyannote.audio>=3.1"
        ) from exc

    model_name = cfg.diarization.model
    logger.info("Loading diarization model: %s", model_name)

    _pipeline_instance = PyannotePipeline.from_pretrained(
        model_name, token=hf_token
    )
    logger.info("Diarization model loaded successfully.")
    return _pipeline_instance


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SegmentRecord:
    """Metadata for a single speaker segment."""

    file_stem: str
    segment_index: int
    speaker_id: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    segment_wav_path: str  # stored as string for JSON serialisation


# ---------------------------------------------------------------------------
# RTTM writing
# ---------------------------------------------------------------------------


def _write_rttm(
    turns: List[Dict[str, Any]], file_stem: str, rttm_path: Path
) -> None:
    """Write speaker turns to an RTTM file.

    RTTM format per line::

        SPEAKER <file_stem> 1 <start> <duration> <NA> <NA> <speaker_id> <NA> <NA>

    Args:
        turns: List of dicts with keys ``speaker``, ``start``, ``end``.
        file_stem: The source file stem used in the RTTM file_id field.
        rttm_path: Output path for the RTTM file.
    """
    rttm_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rttm_path, "w", encoding="utf-8") as fh:
        for turn in turns:
            start = turn["start"]
            duration = turn["end"] - turn["start"]
            speaker = turn["speaker"]
            fh.write(
                f"SPEAKER {file_stem} 1 {start:.3f} {duration:.3f} "
                f"<NA> <NA> {speaker} <NA> <NA>\n"
            )
    logger.debug("Wrote RTTM: %s (%d turns)", rttm_path, len(turns))


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------


def _extract_segments(
    audio: np.ndarray,
    sr: int,
    turns: List[Dict[str, Any]],
    file_stem: str,
    segments_dir: Path,
    min_duration: float,
) -> tuple[List[SegmentRecord], int]:
    """Extract per-speaker audio segments from diarization turns.

    Args:
        audio: Full audio signal (1-D numpy array).
        sr: Sample rate.
        turns: Speaker turn dicts with ``speaker``, ``start``, ``end``.
        file_stem: Source file stem for naming.
        segments_dir: Directory to write segment WAVs.
        min_duration: Minimum segment duration; shorter segments are skipped.

    Returns:
        Tuple of (list of SegmentRecords, count of skipped segments).
    """
    segments_dir.mkdir(parents=True, exist_ok=True)
    records: List[SegmentRecord] = []
    skipped = 0

    for idx, turn in enumerate(turns):
        start = turn["start"]
        end = turn["end"]
        speaker = turn["speaker"]
        duration = end - start

        if duration < min_duration:
            logger.debug(
                "Skipping short segment %d (%.3fs < %.3fs): %s",
                idx, duration, min_duration, speaker,
            )
            skipped += 1
            continue

        # Extract audio slice
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        # Clamp to audio bounds
        start_sample = max(0, start_sample)
        end_sample = min(len(audio), end_sample)

        segment_audio = audio[start_sample:end_sample]

        # Save segment WAV
        segment_filename = f"{file_stem}_{speaker}_{idx:04d}.wav"
        segment_path = segments_dir / segment_filename
        sf.write(str(segment_path), segment_audio, sr, subtype="PCM_16")

        record = SegmentRecord(
            file_stem=file_stem,
            segment_index=idx,
            speaker_id=speaker,
            start_seconds=round(start, 3),
            end_seconds=round(end, 3),
            duration_seconds=round(duration, 3),
            segment_wav_path=str(segment_path),
        )
        records.append(record)

    return records, skipped


# ---------------------------------------------------------------------------
# Annotation parsing — converts pyannote Annotation to plain dicts
# ---------------------------------------------------------------------------


def _annotation_to_turns(annotation: Any) -> List[Dict[str, Any]]:
    """Convert a pyannote ``Annotation`` to a list of turn dicts.

    Args:
        annotation: A ``pyannote.core.Annotation`` object.

    Returns:
        List of ``{"speaker": str, "start": float, "end": float}`` dicts,
        sorted by start time.
    """
    turns: List[Dict[str, Any]] = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "speaker": speaker,
            "start": segment.start,
            "end": segment.end,
        })
    # Sort by start time for deterministic output
    turns.sort(key=lambda t: t["start"])
    return turns


# ---------------------------------------------------------------------------
# Per-file diarization
# ---------------------------------------------------------------------------


def diarize_file(wav_path: Path, pipeline: Any) -> List[SegmentRecord]:
    """Run diarization on a single WAV file.

    Args:
        wav_path: Path to a preprocessed WAV file.
        pipeline: A loaded pyannote diarization pipeline.

    Returns:
        A list of :class:`SegmentRecord` for extracted segments.
    """
    file_stem = wav_path.stem
    diarized_dir = Path(cfg.paths.diarized_dir)
    segments_dir = diarized_dir / "segments"
    rttm_path = diarized_dir / f"{file_stem}.rttm"
    segments_json_path = diarized_dir / f"{file_stem}_segments.json"
    min_duration = cfg.audio.min_segment_duration
    sr = cfg.audio.target_sample_rate

    # --- Run diarization ---
    logger.info("Running diarization on: %s", wav_path.name)
    try:
        annotation = pipeline(
            str(wav_path),
            min_speakers=cfg.diarization.min_speakers,
            max_speakers=cfg.diarization.max_speakers,
        )
    except Exception as exc:
        logger.error("Diarization failed for %s: %s", wav_path.name, exc)
        return []

    # --- Parse annotation into turns ---
    turns = _annotation_to_turns(annotation)

    if not turns:
        logger.warning("No speaker turns detected in %s", wav_path.name)
        return []

    # --- Write RTTM ---
    _write_rttm(turns, file_stem, rttm_path)

    # --- Load audio for segment extraction ---
    try:
        audio, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    except Exception as exc:
        logger.error("Failed to load audio %s for segmentation: %s", wav_path.name, exc)
        return []

    # --- Extract segments ---
    records, skipped = _extract_segments(
        audio, sr, turns, file_stem, segments_dir, min_duration
    )

    # --- Write segments JSON ---
    segments_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(segments_json_path, "w", encoding="utf-8") as fh:
        json.dump(
            [asdict(r) for r in records],
            fh,
            indent=2,
            ensure_ascii=False,
        )
    logger.debug("Wrote segments JSON: %s", segments_json_path)

    # --- Log statistics ---
    unique_speakers = set(t["speaker"] for t in turns)
    durations = [t["end"] - t["start"] for t in turns]
    segment_durations = [r.duration_seconds for r in records]

    logger.info(
        "Diarized: %s | speakers=%d | total_turns=%d | "
        "extracted_segments=%d | skipped=%d (too short)",
        wav_path.name,
        len(unique_speakers),
        len(turns),
        len(records),
        skipped,
    )
    if segment_durations:
        logger.info(
            "  Segment stats: longest=%.3fs | shortest=%.3fs | "
            "mean=%.3fs",
            max(segment_durations),
            min(segment_durations),
            sum(segment_durations) / len(segment_durations),
        )

    return records


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run() -> List[SegmentRecord]:
    """Execute the diarization stage on all files in data/processed/.

    Skips files that already have a corresponding RTTM output in
    data/diarized/.

    Returns:
        A list of :class:`SegmentRecord` for every extracted segment.
    """
    processed_dir = Path(cfg.paths.processed_dir)
    diarized_dir = Path(cfg.paths.diarized_dir)
    diarized_dir.mkdir(parents=True, exist_ok=True)
    (diarized_dir / "segments").mkdir(parents=True, exist_ok=True)

    wav_files = sorted(processed_dir.glob("*.wav"))
    if not wav_files:
        logger.warning(
            "No WAV files found in %s. Nothing to diarize.", processed_dir
        )
        return []

    logger.info("Found %d WAV file(s) in %s", len(wav_files), processed_dir)

    # Load model (will raise if HF_TOKEN missing)
    pipeline = _load_pipeline()

    all_records: List[SegmentRecord] = []
    for idx, wav_path in enumerate(wav_files, 1):
        rttm_path = diarized_dir / f"{wav_path.stem}.rttm"

        # --- Idempotency check ---
        if output_exists(rttm_path):
            logger.info(
                "━━━ [%d/%d] Skipping (already diarized): %s",
                idx, len(wav_files), wav_path.name,
            )
            # Load existing segments from JSON
            segments_json = diarized_dir / f"{wav_path.stem}_segments.json"
            if segments_json.exists():
                try:
                    with open(segments_json, "r", encoding="utf-8") as fh:
                        existing = json.load(fh)
                    for rec_dict in existing:
                        all_records.append(SegmentRecord(**rec_dict))
                except (json.JSONDecodeError, TypeError, KeyError) as exc:
                    logger.warning(
                        "Could not reload segments JSON %s: %s",
                        segments_json, exc,
                    )
            continue

        logger.info(
            "━━━ [%d/%d] Diarizing: %s", idx, len(wav_files), wav_path.name
        )
        records = diarize_file(wav_path, pipeline)
        all_records.extend(records)

        if records:
            logger.info("  ✔ Done: %d segments extracted", len(records))
        else:
            logger.warning("  ⚠ No segments extracted from %s", wav_path.name)

    # --- Summary ---
    total_speakers = len(set(r.speaker_id for r in all_records))
    total_duration = sum(r.duration_seconds for r in all_records)
    logger.info(
        "Diarization complete: %d total segments | %d unique speakers | "
        "%.1fs total duration",
        len(all_records),
        total_speakers,
        total_duration,
    )

    return all_records
