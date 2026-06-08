"""
tests/test_integration.py — End-to-end integration test for VoxPipeline.

Runs the complete pipeline on a synthetic multi-speaker audio sample
and validates that every stage produces correct outputs.

Stages 3 (diarize) and 4 (tag_emotion) use mocked ML models to avoid
requiring GPU, HuggingFace tokens, and large model downloads in CI.
The mocks produce realistic output structures identical to real models.

Mark: ``pytest.mark.integration``

Usage::

    # Run integration tests (no GPU/network required thanks to mocks)
    python -m pytest tests/test_integration.py -m integration -v

    # Skip integration tests in CI
    python -m pytest tests/ -m "not integration" -v
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

# ---------------------------------------------------------------------------
# Mark all tests in this module as integration
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_multi_speaker_audio(output_path: Path, sr: int = 16000) -> None:
    """Create a realistic synthetic multi-speaker audio file.

    Simulates a 2-speaker conversation (~12 seconds):
    - 0.5s silence (leading)
    - Speaker 1 (0.5–3.5s): 220 Hz tone (male-range F0)
    - 0.3s silence gap
    - Speaker 2 (3.8–7.0s): 330 Hz tone (female-range F0)
    - 0.2s silence gap
    - Speaker 1 (7.2–10.5s): 220 Hz tone again
    - 0.5s silence gap
    - Speaker 2 (11.0–12.0s): short utterance, 330 Hz
    - 0.5s silence (trailing)

    Args:
        output_path: Where to save the WAV file.
        sr: Sample rate (default 16000).
    """
    total_duration = 13.0
    t = np.linspace(0, total_duration, int(sr * total_duration), endpoint=False)
    audio = np.zeros_like(t)

    # Add speaker segments with different frequencies
    segments = [
        (0.5, 3.5, 220, 0.3),   # Speaker 1
        (3.8, 7.0, 330, 0.4),   # Speaker 2
        (7.2, 10.5, 220, 0.35), # Speaker 1
        (11.0, 12.0, 330, 0.25),# Speaker 2 (short)
    ]

    for start, end, freq, amplitude in segments:
        start_idx = int(start * sr)
        end_idx = int(end * sr)
        seg_t = t[start_idx:end_idx]
        audio[start_idx:end_idx] = amplitude * np.sin(2 * np.pi * freq * seg_t)

    # Add a tiny amount of noise for realism
    audio += np.random.default_rng(42).normal(0, 0.005, len(audio))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sr, subtype="PCM_16")


class FakeSegment:
    """Mimics pyannote.core.Segment."""

    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class FakeAnnotation:
    """Mimics pyannote.core.Annotation for integration testing."""

    def __init__(self) -> None:
        self._turns = [
            (0.5, 3.5, "SPEAKER_00"),
            (3.8, 7.0, "SPEAKER_01"),
            (7.2, 10.5, "SPEAKER_00"),
            (11.0, 12.0, "SPEAKER_01"),
        ]

    def itertracks(self, yield_label: bool = False):
        for start, end, speaker in self._turns:
            seg = FakeSegment(start, end)
            if yield_label:
                yield seg, None, speaker
            else:
                yield seg


def _mock_emotion_predictions(wav_path: str) -> list:
    """Return mock emotion classifier output."""
    return [
        {"label": "neutral", "score": 0.65},
        {"label": "happy", "score": 0.20},
        {"label": "sad", "score": 0.10},
        {"label": "angry", "score": 0.05},
    ]


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


@pytest.fixture()
def integration_env(tmp_path: Path) -> dict:
    """Set up a complete temporary pipeline environment.

    Creates all directories and a synthetic multi-speaker audio file.
    """
    # Create directory structure
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    diarized_dir = tmp_path / "data" / "diarized"
    segments_dir = diarized_dir / "segments"
    tagged_dir = tmp_path / "data" / "tagged"
    output_dir = tmp_path / "data" / "output"
    logs_dir = tmp_path / "logs"

    for d in [raw_dir, processed_dir, diarized_dir, segments_dir,
              tagged_dir, output_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Create synthetic audio source file
    source_wav = tmp_path / "source_conversation.wav"
    _create_multi_speaker_audio(source_wav)

    return {
        "root": tmp_path,
        "source_wav": source_wav,
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "diarized_dir": diarized_dir,
        "segments_dir": segments_dir,
        "tagged_dir": tagged_dir,
        "output_dir": output_dir,
        "logs_dir": logs_dir,
    }


class TestFullPipeline:
    """End-to-end integration test running all 5 stages."""

    def test_end_to_end(self, integration_env: dict) -> None:
        """Run the full pipeline and validate all outputs."""
        env = integration_env

        # ================================================================
        # Stage 1: ACQUIRE — copy local file to data/raw/
        # ================================================================
        from stages.acquire import acquire_single

        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(env["raw_dir"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            acq_result = acquire_single(
                str(env["source_wav"]), env["raw_dir"]
            )

        assert acq_result.error is None, f"Acquire failed: {acq_result.error}"
        assert acq_result.output_path.exists()
        assert acq_result.output_path.suffix == ".wav"

        raw_wav = acq_result.output_path
        raw_files = list(env["raw_dir"].glob("*.wav"))
        assert len(raw_files) == 1, f"Expected 1 raw WAV, got {len(raw_files)}"

        # ================================================================
        # Stage 2: PREPROCESS — resample, trim silence, normalise
        # ================================================================
        from stages.preprocess import preprocess_file

        processed_wav = env["processed_dir"] / raw_wav.name

        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            pre_result = preprocess_file(raw_wav, processed_wav)

        assert pre_result.error is None, f"Preprocess failed: {pre_result.error}"
        assert pre_result.output_path.exists()
        assert pre_result.trimmed_duration > 0

        # Validate output format
        info = sf.info(str(processed_wav))
        assert info.samplerate == 16000, f"Expected 16kHz, got {info.samplerate}"
        assert info.channels == 1, f"Expected mono, got {info.channels}"

        # Silence was trimmed — trimmed duration should be shorter
        assert pre_result.trimmed_duration < pre_result.original_duration, (
            "Silence trimming should reduce duration"
        )

        # ================================================================
        # Stage 3: DIARIZE — mock pyannote, produce RTTM + segments
        # ================================================================
        from stages.diarize import diarize_file

        mock_pipeline = mock.MagicMock()
        mock_pipeline.return_value = FakeAnnotation()

        with mock.patch("stages.diarize.cfg") as mock_cfg:
            mock_cfg.paths.diarized_dir = str(env["diarized_dir"])
            mock_cfg.paths.processed_dir = str(env["processed_dir"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            dia_records = diarize_file(processed_wav, mock_pipeline)

        # Validate RTTM
        rttm_path = env["diarized_dir"] / f"{processed_wav.stem}.rttm"
        assert rttm_path.exists(), "RTTM file should exist"
        rttm_lines = rttm_path.read_text().strip().split("\n")
        assert len(rttm_lines) >= 1, "RTTM should have at least 1 line"

        # Validate RTTM format
        for line in rttm_lines:
            parts = line.split()
            assert parts[0] == "SPEAKER", f"Bad RTTM type: {parts[0]}"
            assert len(parts) == 10, f"RTTM line should have 10 fields, got {len(parts)}"

        # Validate segment WAVs
        seg_wavs = list(env["segments_dir"].glob("*.wav"))
        assert len(seg_wavs) >= 1, "Should have at least 1 segment WAV"

        # Validate segments JSON
        seg_json = env["diarized_dir"] / f"{processed_wav.stem}_segments.json"
        assert seg_json.exists(), "Segments JSON should exist"
        with open(seg_json) as fh:
            segments_data = json.load(fh)
        assert len(segments_data) >= 1
        assert len(segments_data) == len(dia_records)

        # Check segment properties
        speakers = set(r.speaker_id for r in dia_records)
        assert len(speakers) == 2, f"Expected 2 speakers, got {len(speakers)}"

        # ================================================================
        # Stage 4: TAG EMOTION — mock HuggingFace classifier
        # ================================================================
        from stages.tag_emotion import tag_segment

        tagged_records = []
        for seg_meta in segments_data:
            seg_wav_path = Path(seg_meta["segment_wav_path"])
            if not seg_wav_path.exists():
                continue

            mock_classifier = mock.MagicMock()
            mock_classifier.return_value = _mock_emotion_predictions(
                str(seg_wav_path)
            )

            with mock.patch("stages.tag_emotion.cfg") as mock_cfg:
                mock_cfg.emotion.confidence_threshold = 0.4
                mock_cfg.audio.target_sample_rate = 16000

                result = tag_segment(
                    seg_wav_path, seg_meta, mock_classifier, sr=16000
                )

            tagged_records.append(result)

            # Write tagged JSON (as the real stage would)
            stem_dir = env["tagged_dir"] / result.get("file_stem", "unknown")
            stem_dir.mkdir(parents=True, exist_ok=True)
            json_out = stem_dir / f"{seg_wav_path.stem}.json"
            with open(json_out, "w") as fh:
                json.dump(result, fh, indent=2)

        assert len(tagged_records) >= 1, "Should have tagged at least 1 segment"

        # Validate tagged JSON fields
        for tr in tagged_records:
            assert "emotion" in tr
            assert "emotion_score" in tr
            assert "speaking_style" in tr
            assert "confidence_flag" in tr
            assert tr["emotion"] in (
                "happy", "sad", "angry", "neutral", "fear",
                "disgust", "surprise", "other", "uncertain",
            )

        # Check tagged JSON files exist
        tagged_jsons = list(env["tagged_dir"].rglob("*.json"))
        assert len(tagged_jsons) >= 1

        # ================================================================
        # Stage 5: EXPORT — manifest JSON, CSV, run report
        # ================================================================
        from stages.export import run as export_run

        with mock.patch("stages.export.cfg") as mock_cfg:
            mock_cfg.paths.tagged_dir = str(env["tagged_dir"])
            mock_cfg.paths.diarized_dir = str(env["diarized_dir"])
            mock_cfg.paths.output_dir = str(env["output_dir"])

            export_run()

        # Validate manifest.json
        manifest_json = env["output_dir"] / "manifest.json"
        assert manifest_json.exists(), "manifest.json should exist"
        with open(manifest_json) as fh:
            manifest = json.load(fh)
        assert "metadata" in manifest
        assert "segments" in manifest
        assert manifest["metadata"]["total_segments"] >= 1
        assert len(manifest["segments"]) >= 1

        # Validate manifest.csv
        manifest_csv = env["output_dir"] / "manifest.csv"
        assert manifest_csv.exists(), "manifest.csv should exist"
        with open(manifest_csv, newline="") as fh:
            reader = csv.DictReader(fh)
            csv_rows = list(reader)
        assert len(csv_rows) >= 1
        # Check required columns exist
        expected_cols = {
            "file_stem", "segment_index", "speaker_id",
            "start_seconds", "end_seconds", "duration_seconds",
            "emotion", "emotion_score", "confidence_flag",
            "speaking_style",
        }
        assert expected_cols.issubset(set(csv_rows[0].keys()))

        # Validate run_report.txt
        report_path = env["output_dir"] / "run_report.txt"
        assert report_path.exists(), "run_report.txt should exist"
        report_content = report_path.read_text()
        assert "VoxPipeline" in report_content
        assert "Emotion Distribution" in report_content
        assert "█" in report_content  # ASCII bar chart chars

        # ================================================================
        # Final summary
        # ================================================================
        n_segments = manifest["metadata"]["total_segments"]
        n_speakers = manifest["metadata"]["total_speakers"]
        total_dur = manifest["metadata"]["total_duration_seconds"]

        # Print summary (visible with -v flag)
        print(f"\n{'=' * 60}")
        print("INTEGRATION TEST PASSED")
        print(f"{'=' * 60}")
        print(f"Segments: {n_segments}")
        print(f"Speakers: {n_speakers}")
        print(f"Duration: {total_dur:.2f}s")
        print(f"Emotions: {manifest['metadata']['emotion_distribution']}")
        print(f"Styles:   {manifest['metadata']['style_distribution']}")
        print(f"Files:    {manifest['metadata']['source_files']}")
        print(f"{'=' * 60}")

    def test_idempotency_end_to_end(self, integration_env: dict) -> None:
        """Running the pipeline twice should skip already-processed files."""
        env = integration_env

        from stages.acquire import acquire_single

        # First run — acquire
        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(env["raw_dir"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            result1 = acquire_single(str(env["source_wav"]), env["raw_dir"])

        assert result1.skipped is False

        # Second run — should skip
        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(env["raw_dir"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            result2 = acquire_single(str(env["source_wav"]), env["raw_dir"])

        assert result2.skipped is True
        assert result2.error is None

    def test_preprocessed_wav_is_valid(self, integration_env: dict) -> None:
        """Preprocessed WAV should be 16 kHz mono and pass validate_wav."""
        env = integration_env
        from stages.acquire import acquire_single
        from stages.preprocess import preprocess_file
        from utils.audio_utils import validate_wav

        # Acquire
        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(env["raw_dir"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            acq = acquire_single(str(env["source_wav"]), env["raw_dir"])

        # Preprocess
        out = env["processed_dir"] / acq.output_path.name
        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            preprocess_file(acq.output_path, out)

        assert validate_wav(out) is True
