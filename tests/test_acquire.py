"""
tests/test_acquire.py — Unit tests for the acquisition stage.

Tests cover:
* Successful yt-dlp download (mocked subprocess)
* yt-dlp failure (non-zero exit code)
* Idempotency — existing file returned without calling subprocess
* Local file copy mode
* Batch file parsing (including comment skipping)
* YouTube video ID extraction
* WAV format normalisation
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stages.acquire import (
    AcquireResult,
    _extract_video_id,
    _is_local_path,
    _parse_batch_file,
    acquire_single,
    run,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_raw_dir(tmp_path: Path) -> Path:
    """Create a temporary raw directory."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    return raw


@pytest.fixture()
def sample_wav(tmp_path: Path) -> Path:
    """Create a short synthetic WAV file in a temp location."""
    wav_path = tmp_path / "sample_audio.wav"
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path


# ---------------------------------------------------------------------------
# Video ID extraction
# ---------------------------------------------------------------------------


class TestExtractVideoId:
    """Test YouTube video ID extraction from URLs."""

    def test_standard_url(self) -> None:
        """Standard watch URL."""
        assert _extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_url(self) -> None:
        """youtu.be short URL."""
        assert _extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self) -> None:
        """Embed URL."""
        assert _extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_shorts_url(self) -> None:
        """Shorts URL."""
        assert _extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_non_youtube_url(self) -> None:
        """Non-YouTube URL returns None."""
        assert _extract_video_id("https://example.com/video") is None

    def test_malformed_url(self) -> None:
        """Plain text returns None."""
        assert _extract_video_id("not_a_url") is None


# ---------------------------------------------------------------------------
# Local path detection
# ---------------------------------------------------------------------------


class TestIsLocalPath:
    """Test local path detection."""

    def test_existing_file(self, sample_wav: Path) -> None:
        """Existing file returns True."""
        assert _is_local_path(str(sample_wav)) is True

    def test_nonexistent_path(self) -> None:
        """Non-existent path returns False."""
        assert _is_local_path("/tmp/nonexistent_file_abc123.wav") is False

    def test_url_returns_false(self) -> None:
        """URL string returns False."""
        assert _is_local_path("https://www.youtube.com/watch?v=abc") is False


# ---------------------------------------------------------------------------
# Batch file parsing
# ---------------------------------------------------------------------------


class TestParseBatchFile:
    """Test batch file parsing with comments and blank lines."""

    def test_parse_normal(self, tmp_path: Path) -> None:
        """Parse a batch file with URLs, comments, and blanks."""
        batch = tmp_path / "urls.txt"
        batch.write_text(
            "# This is a comment\n"
            "https://www.youtube.com/watch?v=abc123abc12\n"
            "\n"
            "# Another comment\n"
            "https://www.youtube.com/watch?v=def456def45\n"
            "/local/path/audio.wav\n"
        )
        sources = _parse_batch_file(batch)
        assert len(sources) == 3
        assert sources[0] == "https://www.youtube.com/watch?v=abc123abc12"
        assert sources[1] == "https://www.youtube.com/watch?v=def456def45"
        assert sources[2] == "/local/path/audio.wav"

    def test_parse_empty(self, tmp_path: Path) -> None:
        """Empty file yields empty list."""
        batch = tmp_path / "empty.txt"
        batch.write_text("")
        sources = _parse_batch_file(batch)
        assert sources == []


# ---------------------------------------------------------------------------
# Successful yt-dlp download (mocked)
# ---------------------------------------------------------------------------


class TestDownloadYouTube:
    """Test YouTube download with mocked subprocess."""

    @mock.patch("stages.acquire.subprocess.run")
    def test_successful_download(
        self, mock_run: mock.MagicMock, tmp_raw_dir: Path, sample_wav: Path
    ) -> None:
        """Simulate a successful yt-dlp download."""
        dest = tmp_raw_dir / "Test_Video_dQw4w9WgXcQ.wav"

        def _side_effect(cmd, **kwargs):
            """Dispatch based on the command being called."""
            prog = Path(cmd[0]).name if cmd else ""
            if prog == "yt-dlp":
                # Simulate yt-dlp creating the file
                shutil.copy2(str(sample_wav), str(dest))
                stdout = f"[ExtractAudio] Destination: {dest}\n"
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout=stdout, stderr=""
                )
            elif prog == "ffprobe":
                # Differentiate codec vs duration queries
                if "codec_name" in cmd:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="pcm_s16le\n", stderr=""
                    )
                else:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="2.0\n", stderr=""
                    )
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="", stderr=""
            )

        mock_run.side_effect = _side_effect

        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(tmp_raw_dir)
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1
            mock_cfg.pipeline.max_retries = 3

            result = acquire_single(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_raw_dir
            )

        assert result.error is None
        assert result.skipped is False
        assert result.output_path == dest
        assert result.duration_seconds == 2.0
        assert result.file_size_bytes > 0
        # subprocess.run should have been called (yt-dlp + ffprobe)
        assert mock_run.called

    @mock.patch("stages.acquire.subprocess.run")
    def test_ytdlp_failure(
        self, mock_run: mock.MagicMock, tmp_raw_dir: Path
    ) -> None:
        """Simulate a yt-dlp failure (non-zero exit code)."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="ERROR: Video not available",
        )

        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(tmp_raw_dir)
            mock_cfg.pipeline.max_retries = 3

            result = acquire_single(
                "https://www.youtube.com/watch?v=INVALID_ID__", tmp_raw_dir
            )

        assert result.error is not None
        assert "exited with code 1" in result.error
        assert result.output_path == Path("")


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


class TestIdempotency:
    """Test that already-downloaded files are skipped."""

    @mock.patch("stages.acquire.subprocess.run")
    def test_skip_existing(
        self, mock_run: mock.MagicMock, tmp_raw_dir: Path, sample_wav: Path
    ) -> None:
        """If a file with the video ID exists, return it without downloading."""
        # Pre-place a file with the video ID in its name
        existing = tmp_raw_dir / "SomeTitle_dQw4w9WgXcQ.wav"
        shutil.copy2(str(sample_wav), str(existing))

        # ffprobe calls for duration — simulate
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="2.0\n", stderr=""
        )

        result = acquire_single(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_raw_dir
        )

        assert result.skipped is True
        assert result.error is None
        assert result.output_path == existing
        # yt-dlp should NOT have been called — only ffprobe for duration
        # Check that no call has yt-dlp in its arguments (basenames)
        for call in mock_run.call_args_list:
            args = call[0][0] if call[0] else call[1].get("args", [])
            if args:
                binary_name = Path(args[0]).name
                assert binary_name != "yt-dlp", "yt-dlp should not be called for existing files"


# ---------------------------------------------------------------------------
# Local file copy
# ---------------------------------------------------------------------------


class TestLocalCopy:
    """Test local file copy mode."""

    def test_copy_local_wav(
        self, tmp_raw_dir: Path, sample_wav: Path
    ) -> None:
        """Copy a local WAV to the raw directory."""
        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(tmp_raw_dir)
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            result = acquire_single(str(sample_wav), tmp_raw_dir)

        assert result.error is None
        assert result.skipped is False
        assert result.output_path.exists()
        assert result.output_path.parent == tmp_raw_dir

    def test_copy_idempotent(
        self, tmp_raw_dir: Path, sample_wav: Path
    ) -> None:
        """Second copy of same file is skipped."""
        dest = tmp_raw_dir / sample_wav.name
        shutil.copy2(str(sample_wav), str(dest))

        with mock.patch("stages.acquire.cfg") as mock_cfg:
            mock_cfg.paths.raw_dir = str(tmp_raw_dir)
            mock_cfg.audio.target_sample_rate = 16000
            mock_cfg.audio.target_channels = 1

            result = acquire_single(str(sample_wav), tmp_raw_dir)

        assert result.skipped is True
        assert result.error is None


# ---------------------------------------------------------------------------
# Run entry point with no sources
# ---------------------------------------------------------------------------


class TestRunEntryPoint:
    """Test the run() function."""

    def test_no_sources_warning(self) -> None:
        """Calling run() with no URL or batch file logs warning and returns []."""
        results = run(url=None, batch_file=None)
        assert results == []

    def test_missing_batch_file(self, tmp_path: Path) -> None:
        """Non-existent batch file returns empty results."""
        fake_batch = tmp_path / "does_not_exist.txt"
        results = run(url=None, batch_file=fake_batch)
        assert results == []
