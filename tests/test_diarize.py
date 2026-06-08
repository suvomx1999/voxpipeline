"""
tests/test_diarize.py — Unit tests for the diarization stage.

Tests cover:
* RTTM file writing with correct format
* Segment extraction from audio with proper WAV output
* Short segment filtering (below min_segment_duration)
* Annotation-to-turns conversion
* Idempotency — existing RTTM files are skipped
* Full diarize_file workflow with mocked pyannote pipeline
* run() entry point with mocked model
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stages.diarize import (
    SegmentRecord,
    _annotation_to_turns,
    _extract_segments,
    _write_rttm,
    diarize_file,
    run,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def dirs(tmp_path: Path) -> dict:
    """Create temporary processed and diarized directories."""
    processed = tmp_path / "data" / "processed"
    diarized = tmp_path / "data" / "diarized"
    segments = diarized / "segments"
    processed.mkdir(parents=True)
    diarized.mkdir(parents=True)
    segments.mkdir(parents=True)
    return {"processed": processed, "diarized": diarized, "segments": segments}


@pytest.fixture()
def sample_wav(dirs: dict) -> Path:
    """Create a 10-second synthetic WAV file in the processed directory.

    Simulates a 2-speaker conversation with distinct frequency tones:
    - Speaker 1 (0-3s, 6-8s): 440 Hz sine wave
    - Speaker 2 (3-6s, 8-10s): 880 Hz sine wave
    """
    sr = 16000
    duration = 10.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Mix of frequencies to simulate multi-speaker audio
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    wav_path = dirs["processed"] / "test_conversation.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path


class FakeSegment:
    """Mimics pyannote.core.Segment with start/end attributes."""

    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class FakeAnnotation:
    """Mimics pyannote.core.Annotation returned by the diarization pipeline.

    Yields hardcoded speaker turns for testing.
    """

    def __init__(self, turns: list[tuple[float, float, str]]) -> None:
        """Args:
            turns: List of (start, end, speaker_label) tuples.
        """
        self._turns = turns

    def itertracks(self, yield_label: bool = False):
        """Iterate over tracks, mimicking pyannote API."""
        for start, end, speaker in self._turns:
            segment = FakeSegment(start, end)
            if yield_label:
                yield segment, None, speaker
            else:
                yield segment


def _make_fake_annotation() -> FakeAnnotation:
    """Create a standard fake annotation with 2 speakers and 3 turns."""
    return FakeAnnotation([
        (0.0, 3.0, "SPEAKER_00"),
        (3.0, 6.0, "SPEAKER_01"),
        (6.0, 10.0, "SPEAKER_00"),
    ])


def _make_fake_annotation_with_short() -> FakeAnnotation:
    """Create a fake annotation that includes a short segment (< 0.5s)."""
    return FakeAnnotation([
        (0.0, 3.0, "SPEAKER_00"),
        (3.0, 3.3, "SPEAKER_01"),   # 0.3s — should be skipped
        (3.5, 6.0, "SPEAKER_01"),
        (6.0, 10.0, "SPEAKER_00"),
    ])


# ---------------------------------------------------------------------------
# RTTM writing
# ---------------------------------------------------------------------------


class TestWriteRTTM:
    """Test RTTM file writing."""

    def test_writes_correct_format(self, tmp_path: Path) -> None:
        """RTTM file should contain properly formatted lines."""
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0},
            {"speaker": "SPEAKER_01", "start": 3.0, "end": 6.0},
            {"speaker": "SPEAKER_00", "start": 6.0, "end": 10.0},
        ]
        rttm_path = tmp_path / "test.rttm"
        _write_rttm(turns, "test_file", rttm_path)

        assert rttm_path.exists()
        lines = rttm_path.read_text().strip().split("\n")
        assert len(lines) == 3

        # Parse and validate each line
        for line in lines:
            parts = line.split()
            assert parts[0] == "SPEAKER"
            assert parts[1] == "test_file"
            assert parts[2] == "1"
            assert parts[5] == "<NA>"
            assert parts[6] == "<NA>"
            assert parts[8] == "<NA>"
            assert parts[9] == "<NA>"

        # Check specific values
        line1_parts = lines[0].split()
        assert line1_parts[7] == "SPEAKER_00"
        assert float(line1_parts[3]) == 0.0
        assert float(line1_parts[4]) == pytest.approx(3.0, abs=0.01)

    def test_empty_turns(self, tmp_path: Path) -> None:
        """Empty turn list should produce an empty RTTM file."""
        rttm_path = tmp_path / "empty.rttm"
        _write_rttm([], "empty_file", rttm_path)
        assert rttm_path.exists()
        assert rttm_path.read_text().strip() == ""


# ---------------------------------------------------------------------------
# Annotation to turns conversion
# ---------------------------------------------------------------------------


class TestAnnotationToTurns:
    """Test conversion of pyannote Annotation to turn dicts."""

    def test_converts_correctly(self) -> None:
        """Turns should be extracted with correct speaker/start/end."""
        annotation = _make_fake_annotation()
        turns = _annotation_to_turns(annotation)

        assert len(turns) == 3
        assert turns[0]["speaker"] == "SPEAKER_00"
        assert turns[0]["start"] == 0.0
        assert turns[0]["end"] == 3.0
        assert turns[1]["speaker"] == "SPEAKER_01"
        assert turns[2]["speaker"] == "SPEAKER_00"

    def test_sorted_by_start(self) -> None:
        """Turns should be sorted by start time."""
        # Create annotation with out-of-order turns
        annotation = FakeAnnotation([
            (6.0, 10.0, "SPEAKER_00"),
            (0.0, 3.0, "SPEAKER_00"),
            (3.0, 6.0, "SPEAKER_01"),
        ])
        turns = _annotation_to_turns(annotation)
        starts = [t["start"] for t in turns]
        assert starts == sorted(starts)


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------


class TestExtractSegments:
    """Test audio segment extraction."""

    def test_extracts_all_segments(self, dirs: dict) -> None:
        """All segments above min duration should be extracted."""
        sr = 16000
        audio = 0.5 * np.sin(
            2 * np.pi * 440
            * np.linspace(0, 10.0, int(sr * 10.0), endpoint=False)
        )
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0},
            {"speaker": "SPEAKER_01", "start": 3.0, "end": 6.0},
            {"speaker": "SPEAKER_00", "start": 6.0, "end": 10.0},
        ]

        records, skipped = _extract_segments(
            audio, sr, turns, "test_file", dirs["segments"], min_duration=0.5
        )

        assert len(records) == 3
        assert skipped == 0
        # Verify WAV files were created
        for r in records:
            assert Path(r.segment_wav_path).exists()

    def test_skips_short_segments(self, dirs: dict) -> None:
        """Segments shorter than min_duration should be skipped."""
        sr = 16000
        audio = 0.5 * np.sin(
            2 * np.pi * 440
            * np.linspace(0, 10.0, int(sr * 10.0), endpoint=False)
        )
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0},
            {"speaker": "SPEAKER_01", "start": 3.0, "end": 3.3},  # 0.3s — skip
            {"speaker": "SPEAKER_01", "start": 3.5, "end": 6.0},
            {"speaker": "SPEAKER_00", "start": 6.0, "end": 10.0},
        ]

        records, skipped = _extract_segments(
            audio, sr, turns, "test_file", dirs["segments"], min_duration=0.5
        )

        assert len(records) == 3
        assert skipped == 1

    def test_segment_durations_correct(self, dirs: dict) -> None:
        """Extracted segment durations should match turn boundaries."""
        sr = 16000
        audio = np.zeros(sr * 10)
        turns = [
            {"speaker": "SPEAKER_00", "start": 1.0, "end": 4.0},
        ]

        records, _ = _extract_segments(
            audio, sr, turns, "test_file", dirs["segments"], min_duration=0.5
        )

        assert len(records) == 1
        assert records[0].duration_seconds == pytest.approx(3.0, abs=0.01)
        assert records[0].start_seconds == pytest.approx(1.0, abs=0.01)
        assert records[0].end_seconds == pytest.approx(4.0, abs=0.01)

    def test_segment_wav_properties(self, dirs: dict) -> None:
        """Extracted WAV segments should be 16 kHz mono PCM_16."""
        sr = 16000
        t = np.linspace(0, 5.0, int(sr * 5.0), endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0},
        ]

        records, _ = _extract_segments(
            audio, sr, turns, "test_file", dirs["segments"], min_duration=0.5
        )

        seg_path = Path(records[0].segment_wav_path)
        info = sf.info(str(seg_path))
        assert info.samplerate == 16000
        assert info.channels == 1
        assert info.subtype == "PCM_16"


# ---------------------------------------------------------------------------
# Full diarize_file (mocked pipeline)
# ---------------------------------------------------------------------------


class TestDiarizeFile:
    """Test the full diarize_file function with a mocked pipeline."""

    def test_full_workflow(self, dirs: dict, sample_wav: Path) -> None:
        """diarize_file should produce RTTM, segments, and JSON."""
        fake_annotation = _make_fake_annotation()
        mock_pipeline = mock.MagicMock()
        mock_pipeline.return_value = fake_annotation

        with mock.patch("stages.diarize.cfg") as mock_cfg:
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            records = diarize_file(sample_wav, mock_pipeline)

        # Pipeline was called with the wav path
        mock_pipeline.assert_called_once()

        # 3 segments should be extracted
        assert len(records) == 3

        # RTTM file should exist
        rttm_path = dirs["diarized"] / "test_conversation.rttm"
        assert rttm_path.exists()
        rttm_lines = rttm_path.read_text().strip().split("\n")
        assert len(rttm_lines) == 3

        # Segments JSON should exist
        json_path = dirs["diarized"] / "test_conversation_segments.json"
        assert json_path.exists()
        with open(json_path) as fh:
            json_records = json.load(fh)
        assert len(json_records) == 3

        # Verify JSON content matches records
        for jr in json_records:
            assert "file_stem" in jr
            assert "speaker_id" in jr
            assert "start_seconds" in jr
            assert "end_seconds" in jr
            assert "duration_seconds" in jr
            assert "segment_wav_path" in jr
            assert jr["file_stem"] == "test_conversation"

        # Segment WAV files should exist
        for r in records:
            assert Path(r.segment_wav_path).exists()

    def test_skips_short_segments(self, dirs: dict, sample_wav: Path) -> None:
        """Short segments should be filtered out."""
        fake_annotation = _make_fake_annotation_with_short()
        mock_pipeline = mock.MagicMock()
        mock_pipeline.return_value = fake_annotation

        with mock.patch("stages.diarize.cfg") as mock_cfg:
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            records = diarize_file(sample_wav, mock_pipeline)

        # 4 turns total, 1 short — should get 3 segments
        assert len(records) == 3

    def test_pipeline_error_returns_empty(self, dirs: dict, sample_wav: Path) -> None:
        """If the pipeline raises an exception, return empty list."""
        mock_pipeline = mock.MagicMock()
        mock_pipeline.side_effect = RuntimeError("Model failed")

        with mock.patch("stages.diarize.cfg") as mock_cfg:
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            records = diarize_file(sample_wav, mock_pipeline)

        assert records == []


# ---------------------------------------------------------------------------
# run() entry point
# ---------------------------------------------------------------------------


class TestRunEntryPoint:
    """Test the run() function."""

    def test_run_processes_files(self, dirs: dict, sample_wav: Path) -> None:
        """run() should process all WAVs in the processed directory."""
        fake_annotation = _make_fake_annotation()
        mock_pipeline = mock.MagicMock()
        mock_pipeline.return_value = fake_annotation

        with mock.patch("stages.diarize.cfg") as mock_cfg, \
             mock.patch("stages.diarize._load_pipeline", return_value=mock_pipeline):
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            results = run()

        assert len(results) == 3
        assert all(isinstance(r, SegmentRecord) for r in results)

    def test_run_skips_existing(self, dirs: dict, sample_wav: Path) -> None:
        """run() should skip files that already have RTTM output."""
        # Create a pre-existing RTTM and segments JSON
        rttm_path = dirs["diarized"] / "test_conversation.rttm"
        rttm_path.write_text(
            "SPEAKER test_conversation 1 0.000 3.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
        )
        segments_json = dirs["diarized"] / "test_conversation_segments.json"
        segments_json.write_text(json.dumps([{
            "file_stem": "test_conversation",
            "segment_index": 0,
            "speaker_id": "SPEAKER_00",
            "start_seconds": 0.0,
            "end_seconds": 3.0,
            "duration_seconds": 3.0,
            "segment_wav_path": str(dirs["segments"] / "test_conversation_SPEAKER_00_0000.wav"),
        }]))

        mock_pipeline = mock.MagicMock()

        with mock.patch("stages.diarize.cfg") as mock_cfg, \
             mock.patch("stages.diarize._load_pipeline", return_value=mock_pipeline):
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000

            results = run()

        # Should have loaded from JSON, not called the pipeline
        mock_pipeline.assert_not_called()
        assert len(results) == 1

    def test_run_empty_dir(self, dirs: dict) -> None:
        """run() with no WAVs in processed dir returns empty list."""
        mock_pipeline = mock.MagicMock()

        with mock.patch("stages.diarize.cfg") as mock_cfg, \
             mock.patch("stages.diarize._load_pipeline", return_value=mock_pipeline):
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])

            results = run()

        assert results == []


# ---------------------------------------------------------------------------
# RTTM parsing (validate written files by reading them back)
# ---------------------------------------------------------------------------


class TestRTTMRoundTrip:
    """Test that RTTM files can be parsed back correctly."""

    def test_rttm_round_trip(self, dirs: dict, sample_wav: Path) -> None:
        """Write RTTM via diarize_file, then parse it back and verify."""
        fake_annotation = _make_fake_annotation()
        mock_pipeline = mock.MagicMock()
        mock_pipeline.return_value = fake_annotation

        with mock.patch("stages.diarize.cfg") as mock_cfg:
            mock_cfg.paths.diarized_dir = str(dirs["diarized"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.min_segment_duration = 0.5
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.diarization.min_speakers = 1
            mock_cfg.diarization.max_speakers = 10

            diarize_file(sample_wav, mock_pipeline)

        rttm_path = dirs["diarized"] / "test_conversation.rttm"
        assert rttm_path.exists()

        # Parse the RTTM back
        parsed_turns = []
        for line in rttm_path.read_text().strip().split("\n"):
            parts = line.split()
            parsed_turns.append({
                "type": parts[0],
                "file_id": parts[1],
                "channel": parts[2],
                "start": float(parts[3]),
                "duration": float(parts[4]),
                "speaker": parts[7],
            })

        assert len(parsed_turns) == 3
        assert parsed_turns[0]["type"] == "SPEAKER"
        assert parsed_turns[0]["file_id"] == "test_conversation"
        assert parsed_turns[0]["speaker"] == "SPEAKER_00"
        assert parsed_turns[0]["start"] == pytest.approx(0.0, abs=0.01)
        assert parsed_turns[0]["duration"] == pytest.approx(3.0, abs=0.01)

        assert parsed_turns[1]["speaker"] == "SPEAKER_01"
        assert parsed_turns[1]["start"] == pytest.approx(3.0, abs=0.01)
        assert parsed_turns[1]["duration"] == pytest.approx(3.0, abs=0.01)

        assert parsed_turns[2]["speaker"] == "SPEAKER_00"
        assert parsed_turns[2]["start"] == pytest.approx(6.0, abs=0.01)
        assert parsed_turns[2]["duration"] == pytest.approx(4.0, abs=0.01)
