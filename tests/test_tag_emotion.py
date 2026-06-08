"""
tests/test_tag_emotion.py — Unit tests for the emotion & style tagging stage.

Tests cover:
* Emotion label normalisation for all mapped synonyms
* Score below threshold sets emotion to "uncertain"
* Speaking style classification for all 5 categories
* Acoustic feature computation on synthetic audio
* Full tag_segment workflow with mocked HuggingFace pipeline
* run() entry point with mocked model and segment metadata
* Idempotency — existing tagged JSONs are skipped
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stages.tag_emotion import (
    TagResult,
    classify_speaking_style,
    compute_acoustic_features,
    normalise_emotion_label,
    tag_segment,
    run,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def dirs(tmp_path: Path) -> dict:
    """Create temporary diarized and tagged directories."""
    diarized = tmp_path / "data" / "diarized"
    segments = diarized / "segments"
    tagged = tmp_path / "data" / "tagged"
    diarized.mkdir(parents=True)
    segments.mkdir(parents=True)
    tagged.mkdir(parents=True)
    return {
        "diarized": diarized,
        "segments": segments,
        "tagged": tagged,
    }


@pytest.fixture()
def segment_wav(dirs: dict) -> Path:
    """Create a synthetic segment WAV file (1s, 440 Hz, moderate energy)."""
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = 0.08 * np.sin(2 * np.pi * 440 * t)
    wav_path = dirs["segments"] / "test_conv_SPEAKER_00_0000.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path


@pytest.fixture()
def segment_meta(segment_wav: Path) -> dict:
    """Standard segment metadata matching the segment WAV fixture."""
    return {
        "file_stem": "test_conv",
        "segment_index": 0,
        "speaker_id": "SPEAKER_00",
        "start_seconds": 0.0,
        "end_seconds": 1.0,
        "duration_seconds": 1.0,
        "segment_wav_path": str(segment_wav),
    }


@pytest.fixture()
def segments_json(dirs: dict, segment_wav: Path, segment_meta: dict) -> Path:
    """Write a _segments.json metadata file and return its path."""
    json_path = dirs["diarized"] / "test_conv_segments.json"
    with open(json_path, "w") as fh:
        json.dump([segment_meta], fh)
    return json_path


def _mock_classifier_predictions(
    label: str = "happy", score: float = 0.87
) -> list:
    """Create mock predictions matching HuggingFace pipeline output."""
    return [
        {"label": label, "score": score},
        {"label": "neutral", "score": 1.0 - score},
    ]


# ---------------------------------------------------------------------------
# Emotion label normalisation
# ---------------------------------------------------------------------------


class TestNormaliseEmotionLabel:
    """Test emotion label normalisation for all mapped synonyms."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("angry", "angry"),
            ("ANGRY", "angry"),
            ("anger", "angry"),
            ("ang", "angry"),
            ("happy", "happy"),
            ("HAPPY", "happy"),
            ("happiness", "happy"),
            ("hap", "happy"),
            ("sad", "sad"),
            ("sadness", "sad"),
            ("neutral", "neutral"),
            ("neu", "neutral"),
            ("fear", "fear"),
            ("fearful", "fear"),
            ("fea", "fear"),
            ("disgust", "disgust"),
            ("dis", "disgust"),
            ("surprise", "surprise"),
            ("sur", "surprise"),
        ],
    )
    def test_known_synonyms(self, raw: str, expected: str) -> None:
        """All known synonyms should map to their canonical label."""
        assert normalise_emotion_label(raw) == expected

    def test_unknown_label_returns_other(self) -> None:
        """Unmapped labels should return 'other'."""
        assert normalise_emotion_label("confused") == "other"
        assert normalise_emotion_label("bored") == "other"

    def test_whitespace_handling(self) -> None:
        """Labels with surrounding whitespace should be normalised."""
        assert normalise_emotion_label("  happy  ") == "happy"
        assert normalise_emotion_label(" ANGRY ") == "angry"

    def test_case_insensitive(self) -> None:
        """Normalisation should be case-insensitive."""
        assert normalise_emotion_label("Happy") == "happy"
        assert normalise_emotion_label("SURPRISE") == "surprise"
        assert normalise_emotion_label("Disgust") == "disgust"


# ---------------------------------------------------------------------------
# Speaking style classification
# ---------------------------------------------------------------------------


class TestClassifySpeakingStyle:
    """Test rule-based speaking style classification for all 5 categories."""

    def test_whisper(self) -> None:
        """Low energy (<0.01) should be classified as whisper."""
        features = {"energy_rms": 0.005, "speech_rate_proxy": 4.0}
        assert classify_speaking_style(features) == "whisper"

    def test_loud(self) -> None:
        """High energy (>0.15) should be classified as loud."""
        features = {"energy_rms": 0.20, "speech_rate_proxy": 4.0}
        assert classify_speaking_style(features) == "loud"

    def test_fast(self) -> None:
        """High speech rate (>6.0) with normal energy should be fast."""
        features = {"energy_rms": 0.08, "speech_rate_proxy": 7.5}
        assert classify_speaking_style(features) == "fast"

    def test_slow(self) -> None:
        """Low speech rate (<2.0) with normal energy should be slow."""
        features = {"energy_rms": 0.08, "speech_rate_proxy": 1.5}
        assert classify_speaking_style(features) == "slow"

    def test_normal(self) -> None:
        """Normal energy and rate should be classified as normal."""
        features = {"energy_rms": 0.08, "speech_rate_proxy": 4.0}
        assert classify_speaking_style(features) == "normal"

    def test_energy_takes_priority_over_rate(self) -> None:
        """Energy checks should be evaluated before rate checks."""
        # Whisper energy + fast rate → whisper (energy checked first)
        features = {"energy_rms": 0.005, "speech_rate_proxy": 8.0}
        assert classify_speaking_style(features) == "whisper"

        # Loud energy + slow rate → loud (energy checked first)
        features = {"energy_rms": 0.20, "speech_rate_proxy": 1.0}
        assert classify_speaking_style(features) == "loud"


# ---------------------------------------------------------------------------
# Acoustic feature computation
# ---------------------------------------------------------------------------


class TestComputeAcousticFeatures:
    """Test acoustic feature extraction on synthetic audio."""

    def test_returns_all_keys(self) -> None:
        """Feature dict should contain all expected keys."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)

        features = compute_acoustic_features(audio, sr)

        assert "energy_rms" in features
        assert "pitch_mean_hz" in features
        assert "speech_rate_proxy" in features

    def test_energy_for_quiet_audio(self) -> None:
        """Very quiet audio should have low RMS energy."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.001 * np.sin(2 * np.pi * 440 * t)

        features = compute_acoustic_features(audio, sr)
        assert features["energy_rms"] < 0.01

    def test_energy_for_loud_audio(self) -> None:
        """Loud audio should have higher RMS energy."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.8 * np.sin(2 * np.pi * 440 * t)

        features = compute_acoustic_features(audio, sr)
        assert features["energy_rms"] > 0.1

    def test_pitch_for_440hz_tone(self) -> None:
        """A 440 Hz sine wave should yield ~440 Hz pitch estimate."""
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)

        features = compute_acoustic_features(audio, sr)
        # YIN should estimate close to 440 Hz (allow ±50 Hz tolerance)
        assert 350 < features["pitch_mean_hz"] < 500

    def test_silent_audio(self) -> None:
        """Silent audio should produce near-zero energy and 0 pitch."""
        sr = 16000
        audio = np.zeros(sr)  # 1s silence

        features = compute_acoustic_features(audio, sr)
        assert features["energy_rms"] < 0.001
        assert features["pitch_mean_hz"] == 0.0


# ---------------------------------------------------------------------------
# Confidence threshold
# ---------------------------------------------------------------------------


class TestConfidenceThreshold:
    """Test that low-confidence predictions set emotion to 'uncertain'."""

    def test_below_threshold_is_uncertain(
        self, segment_wav: Path, segment_meta: dict
    ) -> None:
        """Score below threshold should set emotion='uncertain'."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = [
            {"label": "happy", "score": 0.3},
            {"label": "neutral", "score": 0.2},
        ]

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                segment_wav, segment_meta, mock_classifier, sr=16000
            )

        assert result["emotion"] == "uncertain"
        assert result["confidence_flag"] == "uncertain"

    def test_above_threshold_is_high(
        self, segment_wav: Path, segment_meta: dict
    ) -> None:
        """Score above threshold should set confidence_flag='high'."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = [
            {"label": "happy", "score": 0.87},
            {"label": "neutral", "score": 0.13},
        ]

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                segment_wav, segment_meta, mock_classifier, sr=16000
            )

        assert result["emotion"] == "happy"
        assert result["confidence_flag"] == "high"
        assert result["emotion_score"] >= 0.4


# ---------------------------------------------------------------------------
# Full tag_segment workflow
# ---------------------------------------------------------------------------


class TestTagSegment:
    """Test the full tag_segment function with mocked classifier."""

    def test_produces_all_fields(
        self, segment_wav: Path, segment_meta: dict
    ) -> None:
        """Result dict should contain all required fields."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = _mock_classifier_predictions()

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                segment_wav, segment_meta, mock_classifier, sr=16000
            )

        required_fields = [
            "file_stem", "segment_index", "speaker_id",
            "start_seconds", "end_seconds", "duration_seconds",
            "emotion", "emotion_score", "emotion_scores_all",
            "speaking_style", "energy_rms", "pitch_mean_hz",
            "speech_rate_proxy", "confidence_flag",
        ]
        for field in required_fields:
            assert field in result, f"Missing field: {field}"

    def test_emotion_scores_all_normalised(
        self, segment_wav: Path, segment_meta: dict
    ) -> None:
        """All labels in emotion_scores_all should be normalised."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = [
            {"label": "HAPPY", "score": 0.7},
            {"label": "anger", "score": 0.2},
            {"label": "NEU", "score": 0.1},
        ]

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                segment_wav, segment_meta, mock_classifier, sr=16000
            )

        scores = result["emotion_scores_all"]
        # All keys should be canonical labels
        for label in scores:
            assert label in (
                "happy", "angry", "sad", "neutral", "fear",
                "disgust", "surprise", "other",
            ), f"Non-canonical label: {label}"

    def test_preserves_metadata(
        self, segment_wav: Path, segment_meta: dict
    ) -> None:
        """Segment metadata should be passed through to the result."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = _mock_classifier_predictions()

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                segment_wav, segment_meta, mock_classifier, sr=16000
            )

        assert result["file_stem"] == "test_conv"
        assert result["segment_index"] == 0
        assert result["speaker_id"] == "SPEAKER_00"

    def test_error_handling(self, segment_meta: dict) -> None:
        """If the WAV file doesn't exist, return error result."""
        mock_classifier = mock.MagicMock()
        fake_path = Path("/nonexistent/fake.wav")

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
            mock_cfg.emotion.confidence_threshold = 0.4
            mock_cfg.audio.target_sample_rate = 16000

            result = tag_segment(
                fake_path, segment_meta, mock_classifier, sr=16000
            )

        assert result["emotion"] == "error"
        assert result["confidence_flag"] == "error"
        assert "error" in result


# ---------------------------------------------------------------------------
# run() entry point
# ---------------------------------------------------------------------------


class TestRunEntryPoint:
    """Test the run() function."""

    def test_run_processes_segments(
        self, dirs: dict, segments_json: Path, segment_wav: Path
    ) -> None:
        """run() should process all segments and produce tagged JSONs."""
        mock_classifier = mock.MagicMock()
        mock_classifier.return_value = _mock_classifier_predictions()

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg, \
             mock.patch(
                 "stages.tag_emotion._load_classifier",
                 return_value=mock_classifier,
             ):
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.tagged_dir = str(dirs["tagged"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.emotion.batch_size = 8
            mock_cfg.emotion.confidence_threshold = 0.4

            results = run()

        assert len(results) == 1
        assert results[0]["emotion"] == "happy"
        assert results[0]["confidence_flag"] == "high"

        # JSON file should be written
        json_out = dirs["tagged"] / "test_conv" / "test_conv_SPEAKER_00_0000.json"
        assert json_out.exists()

    def test_run_skips_existing(
        self, dirs: dict, segments_json: Path, segment_wav: Path
    ) -> None:
        """run() should skip segments that already have tagged JSON output."""
        # Pre-create tagged JSON
        stem_dir = dirs["tagged"] / "test_conv"
        stem_dir.mkdir(parents=True, exist_ok=True)
        json_out = stem_dir / "test_conv_SPEAKER_00_0000.json"
        json_out.write_text(json.dumps({
            "file_stem": "test_conv",
            "segment_index": 0,
            "speaker_id": "SPEAKER_00",
            "emotion": "happy",
            "emotion_score": 0.87,
            "emotion_scores_all": {"happy": 0.87},
            "speaking_style": "normal",
            "energy_rms": 0.05,
            "pitch_mean_hz": 440.0,
            "speech_rate_proxy": 4.0,
            "confidence_flag": "high",
        }))

        mock_classifier = mock.MagicMock()

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg, \
             mock.patch(
                 "stages.tag_emotion._load_classifier",
                 return_value=mock_classifier,
             ):
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.tagged_dir = str(dirs["tagged"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.emotion.batch_size = 8
            mock_cfg.emotion.confidence_threshold = 0.4

            results = run()

        # Classifier should NOT have been called (skipped)
        mock_classifier.assert_not_called()
        assert len(results) == 1

    def test_run_empty_diarized(self, dirs: dict) -> None:
        """run() with no segments metadata returns empty list."""
        mock_classifier = mock.MagicMock()

        with mock.patch("stages.tag_emotion.cfg") as mock_cfg, \
             mock.patch(
                 "stages.tag_emotion._load_classifier",
                 return_value=mock_classifier,
             ):
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.tagged_dir = str(dirs["tagged"])
            mock_cfg.emotion.batch_size = 8

            results = run()

        assert results == []
