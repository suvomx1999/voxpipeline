"""
tests/test_preprocess.py — Unit tests for the preprocessing stage.

Tests cover:
* Silence trimming on a synthetic sine wave with silence padding
* Peak normalisation to −3 dBFS
* Output is 16 kHz mono WAV (validated via audio_utils)
* Idempotency (skips already-processed files)
* Duration assertions after trimming
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stages.preprocess import (
    PreprocessResult,
    _peak_normalise,
    _trim_silence,
    preprocess_file,
    run,
)
from utils.audio_utils import get_audio_info, validate_wav


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def dirs(tmp_path: Path) -> dict:
    """Create temporary raw and processed directories."""
    raw = tmp_path / "data" / "raw"
    processed = tmp_path / "data" / "processed"
    raw.mkdir(parents=True)
    processed.mkdir(parents=True)
    return {"raw": raw, "processed": processed}


@pytest.fixture()
def sine_with_silence(dirs: dict) -> Path:
    """Create a 5-second 16 kHz mono sine wave with ~1s silence at each end.

    Structure: 1s silence + 3s tone + 1s silence = 5s total.
    """
    sr = 16000
    silence_dur = 1.0
    tone_dur = 3.0

    silence = np.zeros(int(sr * silence_dur))
    t = np.linspace(0, tone_dur, int(sr * tone_dur), endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)

    audio = np.concatenate([silence, tone, silence])
    wav_path = dirs["raw"] / "test_sine.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path


# ---------------------------------------------------------------------------
# Trim silence
# ---------------------------------------------------------------------------


class TestTrimSilence:
    """Test silence trimming function."""

    def test_trims_silence(self) -> None:
        """Silence padding should be removed from both ends."""
        sr = 16000
        silence = np.zeros(int(sr * 1.0))
        tone = 0.5 * np.sin(
            2 * np.pi * 440 * np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
        )
        audio = np.concatenate([silence, tone, silence])

        trimmed, start, end = _trim_silence(audio, sr, top_db=40)

        # Trimmed audio should be approximately 3 seconds
        trimmed_dur = len(trimmed) / sr
        assert 2.8 <= trimmed_dur <= 3.2, f"Trimmed duration {trimmed_dur} not in expected range"
        assert start > 0, "Should have trimmed from start"
        assert end > 0, "Should have trimmed from end"

    def test_no_silence(self) -> None:
        """Audio with no silence should be returned unchanged."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)

        trimmed, start, end = _trim_silence(audio, sr, top_db=40)
        # Should be approximately unchanged (maybe tiny trim at edges)
        assert len(trimmed) / sr >= 0.95


# ---------------------------------------------------------------------------
# Peak normalisation
# ---------------------------------------------------------------------------


class TestPeakNormalise:
    """Test peak normalisation function."""

    def test_normalise_to_target(self) -> None:
        """Audio should be normalised to −3 dBFS peak."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)  # low amplitude

        normalised, peak_before, peak_after = _peak_normalise(audio, target_dbfs=-3.0)

        target_peak = 10 ** (-3 / 20)  # ≈ 0.7079
        assert abs(peak_after - target_peak) < 0.01, (
            f"Peak after {peak_after} should be near {target_peak}"
        )
        assert peak_before < peak_after, "Peak should increase for quiet audio"

    def test_already_loud(self) -> None:
        """Already-loud audio should be scaled down."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.95 * np.sin(2 * np.pi * 440 * t)

        normalised, peak_before, peak_after = _peak_normalise(audio, target_dbfs=-3.0)

        target_peak = 10 ** (-3 / 20)
        assert abs(peak_after - target_peak) < 0.01


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------


class TestPreprocessFile:
    """Test the full preprocess_file function."""

    def test_preprocess_synthetic(
        self, dirs: dict, sine_with_silence: Path
    ) -> None:
        """Preprocess a synthetic file: trimmed, normalised, valid WAV."""
        out_path = dirs["processed"] / "test_sine.wav"

        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            result = preprocess_file(sine_with_silence, out_path)

        # Result checks
        assert result.error is None
        assert result.skipped is False
        assert result.output_path == out_path
        assert result.output_path.exists()

        # Duration: original ~5s, trimmed should be ~3s (±0.2s tolerance)
        assert 4.8 <= result.original_duration <= 5.2, (
            f"Original duration {result.original_duration} not ~5s"
        )
        assert 2.8 <= result.trimmed_duration <= 3.2, (
            f"Trimmed duration {result.trimmed_duration} not ~3s"
        )

        # Output file validation
        info = get_audio_info(out_path)
        assert info["sample_rate"] == 16000
        assert info["channels"] == 1

        # validate_wav should pass
        assert validate_wav(out_path) is True

    def test_preprocess_peak_normalised(
        self, dirs: dict, sine_with_silence: Path
    ) -> None:
        """Output peak should be at −3 dBFS."""
        out_path = dirs["processed"] / "test_sine.wav"

        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            preprocess_file(sine_with_silence, out_path)

        # Read back and check peak
        audio, sr = sf.read(str(out_path))
        peak = float(np.max(np.abs(audio)))
        target_peak = 10 ** (-3 / 20)  # ≈ 0.7079
        assert abs(peak - target_peak) < 0.02, (
            f"Output peak {peak} not near target {target_peak}"
        )


# ---------------------------------------------------------------------------
# Run entry point
# ---------------------------------------------------------------------------


class TestRunEntryPoint:
    """Test the run() function."""

    def test_run_processes_files(
        self, dirs: dict, sine_with_silence: Path
    ) -> None:
        """run() should process all WAVs in the raw directory."""
        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(dirs["raw"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            results = run()

        assert len(results) == 1
        assert results[0].error is None
        assert results[0].skipped is False
        assert results[0].output_path.exists()

    def test_run_skips_existing(
        self, dirs: dict, sine_with_silence: Path
    ) -> None:
        """run() should skip files that already have processed output."""
        # Create a pre-existing processed file
        out_path = dirs["processed"] / "test_sine.wav"
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")

        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(dirs["raw"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.audio.silence_threshold_db = -40

            results = run()

        assert len(results) == 1
        assert results[0].skipped is True

    def test_run_empty_dir(self, dirs: dict) -> None:
        """run() with no WAVs in raw dir returns empty list."""
        with mock.patch("stages.preprocess.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(dirs["raw"])
            mock_cfg.paths.processed_dir = str(dirs["processed"])

            results = run()

        assert results == []
