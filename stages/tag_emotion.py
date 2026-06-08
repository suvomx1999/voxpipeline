"""
stages/tag_emotion.py — Stage 4: Emotion & speaking-style tagging.

Classifies each speech segment by emotion (model-based via HuggingFace
wav2vec2) and speaking style (rule-based acoustics using librosa).

Processing steps per segment:
  1. Load audio with librosa (16 kHz mono)
  2. Run HuggingFace audio-classification pipeline → emotion label + scores
  3. Normalise emotion labels to canonical set
  4. Compute acoustic features (energy, pitch, speech rate proxy)
  5. Classify speaking style from acoustic features
  6. Write per-segment JSON to data/tagged/<stem>/<segment_name>.json
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from config import cfg
from utils.file_utils import output_exists
from utils.logger import get_logger

logger = get_logger("tag_emotion")

# ---------------------------------------------------------------------------
# Emotion label normalisation map
# ---------------------------------------------------------------------------

_EMOTION_MAP: Dict[str, str] = {
    "ang": "angry",
    "angry": "angry",
    "anger": "angry",
    "hap": "happy",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
    "neu": "neutral",
    "neutral": "neutral",
    "fea": "fear",
    "fear": "fear",
    "fearful": "fear",
    "dis": "disgust",
    "disgust": "disgust",
    "sur": "surprise",
    "surprise": "surprise",
}


def normalise_emotion_label(raw_label: str) -> str:
    """Normalise a raw emotion label to a canonical form.

    Converts to lowercase and maps synonyms (e.g. ``"ANGRY"`` → ``"angry"``,
    ``"happiness"`` → ``"happy"``). Unmapped labels return ``"other"``.

    Args:
        raw_label: Raw label string from the model.

    Returns:
        Canonical emotion label string.
    """
    normalised = raw_label.strip().lower()
    return _EMOTION_MAP.get(normalised, "other")


# ---------------------------------------------------------------------------
# Module-level model singleton
# ---------------------------------------------------------------------------

_classifier_instance: Any = None


def _load_classifier() -> Any:
    """Load the HuggingFace audio-classification pipeline (cached singleton).

    Uses the model specified in ``cfg.emotion.model``. Selects CUDA device
    if available, otherwise CPU.

    Returns:
        A ``transformers.Pipeline`` for audio classification.

    Raises:
        ImportError: If ``transformers`` or ``torch`` is not installed.
    """
    global _classifier_instance
    if _classifier_instance is not None:
        return _classifier_instance

    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise ImportError(
            "transformers and torch are required for emotion tagging. "
            "Install with: pip install transformers torch torchaudio"
        ) from exc

    device = 0 if torch.cuda.is_available() else -1
    device_name = "cuda" if device == 0 else "cpu"
    model_name = cfg.emotion.model

    logger.info(
        "Loading emotion model: %s (device=%s)", model_name, device_name
    )

    _classifier_instance = hf_pipeline(
        "audio-classification",
        model=model_name,
        device=device,
    )
    logger.info("Emotion model loaded successfully.")
    return _classifier_instance


# ---------------------------------------------------------------------------
# Acoustic feature extraction (for speaking style)
# ---------------------------------------------------------------------------


def compute_acoustic_features(
    audio: np.ndarray, sr: int
) -> Dict[str, float]:
    """Compute acoustic features for speaking-style classification.

    Features computed:
    - ``energy_rms``: Root-mean-square energy of the signal.
    - ``pitch_mean_hz``: Mean fundamental frequency via the YIN algorithm.
    - ``speech_rate_proxy``: Estimated syllable rate from zero-crossing
      peak density (peaks per second in the zero-crossing rate curve).

    Args:
        audio: 1-D audio array.
        sr: Sample rate.

    Returns:
        Dict with keys ``energy_rms``, ``pitch_mean_hz``,
        ``speech_rate_proxy``.
    """
    # --- Energy: RMS ---
    rms = librosa.feature.rms(y=audio)
    energy_rms = float(np.mean(rms))

    # --- Pitch: YIN fundamental frequency ---
    try:
        f0 = librosa.yin(
            audio, fmin=50, fmax=500, sr=sr
        )
        # Filter out unvoiced frames: YIN returns fmin for sub-threshold
        # and fmax for silent/unvoiced frames — exclude both boundaries
        voiced_f0 = f0[(f0 > 60) & (f0 < 490)]
        pitch_mean_hz = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
    except Exception as exc:
        logger.warning("Pitch estimation failed: %s", exc)
        pitch_mean_hz = 0.0

    # --- Speech rate proxy: zero-crossing rate peaks per second ---
    try:
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        # Count local peaks in the ZCR curve as a proxy for syllable onsets
        # A "peak" is where ZCR[i] > ZCR[i-1] and ZCR[i] > ZCR[i+1]
        if len(zcr) >= 3:
            peaks = 0
            for i in range(1, len(zcr) - 1):
                if zcr[i] > zcr[i - 1] and zcr[i] > zcr[i + 1]:
                    peaks += 1
            duration = len(audio) / sr
            speech_rate_proxy = peaks / duration if duration > 0 else 0.0
        else:
            speech_rate_proxy = 0.0
    except Exception as exc:
        logger.warning("Speech rate estimation failed: %s", exc)
        speech_rate_proxy = 0.0

    return {
        "energy_rms": round(energy_rms, 6),
        "pitch_mean_hz": round(pitch_mean_hz, 1),
        "speech_rate_proxy": round(speech_rate_proxy, 1),
    }


def classify_speaking_style(features: Dict[str, float]) -> str:
    """Classify speaking style from acoustic features (rule-based).

    Classification rules (evaluated in order):
    - ``"whisper"`` if energy < 0.01
    - ``"loud"`` if energy > 0.15
    - ``"fast"`` if speech_rate_proxy > 6.0
    - ``"slow"`` if speech_rate_proxy < 2.0
    - ``"normal"`` otherwise

    Args:
        features: Dict with ``energy_rms`` and ``speech_rate_proxy``.

    Returns:
        One of: ``"whisper"``, ``"loud"``, ``"fast"``, ``"slow"``,
        ``"normal"``.
    """
    energy = features.get("energy_rms", 0.0)
    rate = features.get("speech_rate_proxy", 0.0)

    if energy < 0.01:
        return "whisper"
    if energy > 0.15:
        return "loud"
    if rate > 6.0:
        return "fast"
    if rate < 2.0:
        return "slow"
    return "normal"


# ---------------------------------------------------------------------------
# Per-segment tagging
# ---------------------------------------------------------------------------


@dataclass
class TagResult:
    """Result of tagging a single segment."""

    segment_name: str
    emotion: str
    emotion_score: float
    emotion_scores_all: Dict[str, float]
    speaking_style: str
    energy_rms: float
    pitch_mean_hz: float
    speech_rate_proxy: float
    confidence_flag: str
    error: Optional[str]


def tag_segment(
    segment_wav_path: Path,
    segment_meta: Dict[str, Any],
    classifier: Any,
    sr: int = 16000,
) -> Dict[str, Any]:
    """Tag a single segment with emotion and speaking style.

    Args:
        segment_wav_path: Path to the segment WAV file.
        segment_meta: Metadata dict from ``_segments.json`` (contains
            ``file_stem``, ``segment_index``, ``speaker_id``, etc.).
        classifier: The HuggingFace audio-classification pipeline.
        sr: Target sample rate for loading.

    Returns:
        A dict with all tag fields ready for JSON export.
    """
    threshold = cfg.emotion.confidence_threshold

    try:
        # --- Load audio ---
        audio, _ = librosa.load(str(segment_wav_path), sr=sr, mono=True)

        # --- Emotion classification ---
        predictions = classifier(str(segment_wav_path))

        # Build scores dict (normalise all labels)
        scores_all: Dict[str, float] = {}
        for pred in predictions:
            label = normalise_emotion_label(pred["label"])
            score = round(float(pred["score"]), 4)
            # Accumulate if multiple raw labels map to same canonical
            scores_all[label] = scores_all.get(label, 0.0) + score

        # Top-1 emotion
        if scores_all:
            top_label = max(scores_all, key=scores_all.get)  # type: ignore[arg-type]
            top_score = scores_all[top_label]
        else:
            top_label = "unknown"
            top_score = 0.0

        # Confidence flag
        if top_score >= threshold:
            emotion = top_label
            confidence_flag = "high"
        else:
            emotion = "uncertain"
            confidence_flag = "uncertain"

        # --- Acoustic features & speaking style ---
        features = compute_acoustic_features(audio, sr)
        style = classify_speaking_style(features)

        result = {
            "file_stem": segment_meta.get("file_stem", ""),
            "segment_index": segment_meta.get("segment_index", 0),
            "speaker_id": segment_meta.get("speaker_id", ""),
            "start_seconds": segment_meta.get("start_seconds", 0.0),
            "end_seconds": segment_meta.get("end_seconds", 0.0),
            "duration_seconds": segment_meta.get("duration_seconds", 0.0),
            "emotion": emotion,
            "emotion_score": round(top_score, 4),
            "emotion_scores_all": scores_all,
            "speaking_style": style,
            "energy_rms": features["energy_rms"],
            "pitch_mean_hz": features["pitch_mean_hz"],
            "speech_rate_proxy": features["speech_rate_proxy"],
            "confidence_flag": confidence_flag,
        }

        logger.info(
            "Tagged: %s | emotion=%s (%.2f, %s) | style=%s",
            segment_wav_path.name,
            emotion,
            top_score,
            confidence_flag,
            style,
        )

        return result

    except Exception as exc:
        logger.error("Failed to tag segment %s: %s", segment_wav_path, exc)
        return {
            "file_stem": segment_meta.get("file_stem", ""),
            "segment_index": segment_meta.get("segment_index", 0),
            "speaker_id": segment_meta.get("speaker_id", ""),
            "start_seconds": segment_meta.get("start_seconds", 0.0),
            "end_seconds": segment_meta.get("end_seconds", 0.0),
            "duration_seconds": segment_meta.get("duration_seconds", 0.0),
            "emotion": "error",
            "emotion_score": 0.0,
            "emotion_scores_all": {},
            "speaking_style": "unknown",
            "energy_rms": 0.0,
            "pitch_mean_hz": 0.0,
            "speech_rate_proxy": 0.0,
            "confidence_flag": "error",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run() -> List[Dict[str, Any]]:
    """Execute emotion and style tagging on all diarized segments.

    Reads segment metadata from ``data/diarized/*_segments.json``,
    loads the corresponding WAV files, runs emotion classification and
    acoustic feature extraction, and writes per-segment JSON files to
    ``data/tagged/<file_stem>/<segment_name>.json``.

    Returns:
        A list of per-segment tag dictionaries.
    """
    diarized_dir = Path(cfg.paths.diarized_dir)
    tagged_dir = Path(cfg.paths.tagged_dir)
    tagged_dir.mkdir(parents=True, exist_ok=True)
    sr = cfg.audio.target_sample_rate
    batch_size = cfg.emotion.batch_size

    # --- Discover segment metadata files ---
    meta_files = sorted(diarized_dir.glob("*_segments.json"))
    if not meta_files:
        logger.warning(
            "No segment metadata files found in %s. "
            "Run diarize stage first.",
            diarized_dir,
        )
        return []

    # --- Load classifier ---
    classifier = _load_classifier()

    all_results: List[Dict[str, Any]] = []
    total_segments = 0
    skipped_segments = 0

    for meta_file in meta_files:
        try:
            with open(meta_file, "r", encoding="utf-8") as fh:
                segments = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read metadata %s: %s", meta_file, exc)
            continue

        file_stem = meta_file.stem.replace("_segments", "")
        stem_tagged_dir = tagged_dir / file_stem
        stem_tagged_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "━━━ Tagging %d segments from: %s",
            len(segments), meta_file.name,
        )

        for seg_meta in segments:
            total_segments += 1
            seg_wav_path = Path(seg_meta.get("segment_wav_path", ""))

            if not seg_wav_path.exists():
                logger.error(
                    "Segment WAV not found: %s", seg_wav_path
                )
                continue

            # Build output JSON path
            seg_name = seg_wav_path.stem
            json_out = stem_tagged_dir / f"{seg_name}.json"

            # --- Idempotency check ---
            if output_exists(json_out):
                logger.info("  ↩ Skipping (already tagged): %s", seg_name)
                skipped_segments += 1
                # Load existing result
                try:
                    with open(json_out, "r", encoding="utf-8") as fh:
                        existing = json.load(fh)
                    all_results.append(existing)
                except (json.JSONDecodeError, OSError):
                    pass
                continue

            # --- Tag segment ---
            result = tag_segment(seg_wav_path, seg_meta, classifier, sr)
            all_results.append(result)

            # --- Write JSON ---
            with open(json_out, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2, ensure_ascii=False)

    # --- Summary ---
    emotion_dist: Dict[str, int] = {}
    style_dist: Dict[str, int] = {}
    for r in all_results:
        em = r.get("emotion", "unknown")
        emotion_dist[em] = emotion_dist.get(em, 0) + 1
        st = r.get("speaking_style", "unknown")
        style_dist[st] = style_dist.get(st, 0) + 1

    logger.info(
        "Tagging complete: %d tagged, %d skipped, %d total",
        total_segments - skipped_segments,
        skipped_segments,
        total_segments,
    )
    logger.info("Emotion distribution: %s", json.dumps(emotion_dist))
    logger.info("Style distribution: %s", json.dumps(style_dist))

    return all_results
