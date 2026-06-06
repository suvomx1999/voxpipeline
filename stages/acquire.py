"""
stages/acquire.py — Stage 1: Audio/video acquisition.

Downloads audio from YouTube URLs (via yt-dlp), copies local files,
and normalises everything to WAV format.

Supports three input modes:
* Single URL:  ``--url <url>``
* Batch file:  ``--batch urls.txt`` (one URL or local path per line)
* Local file:  if the "URL" is a path that exists on disk, copies it
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from config import cfg
from utils.file_utils import append_failed, find_file_with_id
from utils.logger import get_logger

logger = get_logger("acquire")

# Regex to extract YouTube video IDs from common URL formats
_YT_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|/embed/|/v/|/shorts/)([A-Za-z0-9_-]{11})"
)

# Path to the failed-files ledger
_FAILED_FILE = Path("failed_files.txt")

# Project root (directory containing config.yaml / stages/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_binary(name: str) -> str:
    """Resolve the path to a CLI binary, preferring the project venv.

    Resolution order:
      1. ``<project_root>/.venv/bin/<name>``
      2. The current interpreter's ``sys.prefix`` (active venv)
      3. System PATH lookup via ``shutil.which``
      4. Falls back to bare *name* (will raise FileNotFoundError on use)

    Args:
        name: Executable name (e.g. ``"yt-dlp"``, ``"ffmpeg"``).

    Returns:
        Absolute path string to the binary, or the bare name.
    """
    # 1. Project-local venv
    venv_bin = _PROJECT_ROOT / ".venv" / "bin" / name
    if venv_bin.exists() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)

    # 2. Active interpreter venv
    prefix_bin = Path(sys.prefix) / "bin" / name
    if prefix_bin.exists() and os.access(prefix_bin, os.X_OK):
        return str(prefix_bin)

    # 3. System PATH
    found = shutil.which(name)
    if found:
        return found

    # 4. Bare name — subprocess will raise FileNotFoundError
    return name


@dataclass
class AcquireResult:
    """Result of a single acquisition operation."""

    source_url: str
    output_path: Path
    duration_seconds: float
    file_size_bytes: int
    skipped: bool
    error: Optional[str]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_video_id(url: str) -> Optional[str]:
    """Extract an 11-character YouTube video ID from *url*.

    Args:
        url: A YouTube URL (various formats supported).

    Returns:
        The video ID string, or ``None`` if no match is found.
    """
    match = _YT_ID_RE.search(url)
    return match.group(1) if match else None


def _is_local_path(source: str) -> bool:
    """Return *True* if *source* looks like a local filesystem path.

    Args:
        source: A URL or file-system path.

    Returns:
        ``True`` when *source* points to an existing file.
    """
    return Path(source).exists()


def _get_audio_duration(path: Path) -> float:
    """Return the duration (seconds) of an audio file using ffprobe.

    Args:
        path: Path to the audio file.

    Returns:
        Duration in seconds, or ``0.0`` on failure.
    """
    try:
        result = subprocess.run(
            [
                _resolve_binary("ffprobe"),
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return float(result.stdout.strip()) if result.returncode == 0 else 0.0
    except (subprocess.SubprocessError, ValueError, FileNotFoundError) as exc:
        logger.warning("Could not determine duration for %s: %s", path, exc)
        return 0.0


def _get_audio_codec(path: Path) -> str:
    """Return the codec name of an audio file using ffprobe.

    Args:
        path: Path to the audio file.

    Returns:
        Codec string (e.g. ``"pcm_s16le"``) or ``"unknown"`` on failure.
    """
    try:
        result = subprocess.run(
            [
                _resolve_binary("ffprobe"),
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        codec = result.stdout.strip()
        return codec if codec else "unknown"
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        logger.warning("Could not determine codec for %s: %s", path, exc)
        return "unknown"


def _convert_to_wav(input_path: Path, output_path: Path) -> bool:
    """Convert *input_path* to a 16 kHz mono WAV at *output_path*.

    Uses ffmpeg with the configured sample rate and channel count.

    Args:
        input_path: Source audio file (any ffmpeg-supported format).
        output_path: Destination ``.wav`` path.

    Returns:
        ``True`` on success, ``False`` on failure.
    """
    sr = cfg.audio.target_sample_rate
    ch = cfg.audio.target_channels
    try:
        result = subprocess.run(
            [
                _resolve_binary("ffmpeg"),
                "-y",
                "-i", str(input_path),
                "-ar", str(sr),
                "-ac", str(ch),
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.error(
                "ffmpeg conversion failed for %s: %s",
                input_path,
                result.stderr[:500],
            )
            return False
        return True
    except subprocess.SubprocessError as exc:
        logger.error("ffmpeg subprocess error for %s: %s", input_path, exc)
        return False


def _download_youtube(url: str, raw_dir: Path) -> AcquireResult:
    """Download best-audio from YouTube using yt-dlp.

    Args:
        url: YouTube URL.
        raw_dir: Directory to save the downloaded file.

    Returns:
        An :class:`AcquireResult` describing the outcome.
    """
    video_id = _extract_video_id(url)

    # --- Idempotency: check if already downloaded ---
    if video_id:
        existing = find_file_with_id(raw_dir, video_id)
        if existing is not None:
            logger.info("Already downloaded (id=%s), skipping: %s", video_id, existing)
            duration = _get_audio_duration(existing)
            return AcquireResult(
                source_url=url,
                output_path=existing,
                duration_seconds=duration,
                file_size_bytes=existing.stat().st_size if existing.exists() else 0,
                skipped=True,
                error=None,
            )

    # --- Download via yt-dlp subprocess ---
    output_template = str(raw_dir / "%(title)s_%(id)s.%(ext)s")
    yt_dlp_bin = _resolve_binary("yt-dlp")
    cmd = [
        yt_dlp_bin,
        "-f", "bestaudio/best",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "-o", output_template,
        "--no-playlist",
        "--retries", str(cfg.pipeline.max_retries),
        "--socket-timeout", "30",
        url,
    ]

    logger.info("Downloading: %s", url)
    logger.debug("yt-dlp command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        error_msg = f"yt-dlp timed out for {url}"
        logger.error(error_msg)
        append_failed(_FAILED_FILE, url)
        return AcquireResult(
            source_url=url,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )
    except FileNotFoundError:
        error_msg = (
            f"yt-dlp not found on PATH. Install with: pip install yt-dlp"
        )
        logger.error(error_msg)
        append_failed(_FAILED_FILE, url)
        return AcquireResult(
            source_url=url,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )
    except subprocess.SubprocessError as exc:
        error_msg = f"yt-dlp subprocess error for {url}: {exc}"
        logger.error(error_msg)
        append_failed(_FAILED_FILE, url)
        return AcquireResult(
            source_url=url,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )

    if result.returncode != 0:
        error_msg = (
            f"yt-dlp exited with code {result.returncode} for {url}: "
            f"{result.stderr[:500]}"
        )
        logger.error(error_msg)
        append_failed(_FAILED_FILE, url)
        return AcquireResult(
            source_url=url,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )

    # --- Locate the downloaded file ---
    downloaded_path = _parse_yt_dlp_output(result.stdout, raw_dir, video_id)
    if downloaded_path is None:
        error_msg = f"Could not locate downloaded file for {url}"
        logger.error(error_msg)
        append_failed(_FAILED_FILE, url)
        return AcquireResult(
            source_url=url,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )

    # --- Ensure WAV format ---
    downloaded_path = _ensure_wav(downloaded_path, raw_dir)

    codec = _get_audio_codec(downloaded_path)
    duration = _get_audio_duration(downloaded_path)
    file_size = downloaded_path.stat().st_size if downloaded_path.exists() else 0

    logger.info(
        "Downloaded: %s | codec=%s | duration=%.1fs | size=%d bytes",
        downloaded_path.name,
        codec,
        duration,
        file_size,
    )

    return AcquireResult(
        source_url=url,
        output_path=downloaded_path,
        duration_seconds=duration,
        file_size_bytes=file_size,
        skipped=False,
        error=None,
    )


def _parse_yt_dlp_output(
    stdout: str, raw_dir: Path, video_id: Optional[str]
) -> Optional[Path]:
    """Parse yt-dlp stdout to find the saved file path.

    Looks for lines like:
        ``[ExtractAudio] Destination: <path>``
        ``[download] Destination: <path>``
        ``[download] <path> has already been downloaded``

    Falls back to scanning *raw_dir* for a file containing the video ID.

    Args:
        stdout: The complete stdout text from yt-dlp.
        raw_dir: The download directory.
        video_id: The YouTube video ID (may be ``None``).

    Returns:
        Resolved :class:`Path` or ``None``.
    """
    # Strategy 1: look for Destination lines
    for line in stdout.splitlines():
        for marker in (
            "[ExtractAudio] Destination: ",
            "[download] Destination: ",
        ):
            if marker in line:
                path_str = line.split(marker, 1)[1].strip()
                candidate = Path(path_str)
                if candidate.exists():
                    return candidate

        # Already downloaded
        if "has already been downloaded" in line:
            # Format: "[download] <path> has already been downloaded"
            match = re.search(r"\[download\]\s+(.+?)\s+has already been downloaded", line)
            if match:
                candidate = Path(match.group(1))
                if candidate.exists():
                    return candidate

    # Strategy 2: scan directory for matching video ID
    if video_id:
        found = find_file_with_id(raw_dir, video_id)
        if found is not None:
            return found

    return None


def _ensure_wav(path: Path, raw_dir: Path) -> Path:
    """If *path* is not a ``.wav``, convert it and delete the original.

    Args:
        path: Downloaded audio file.
        raw_dir: Directory where WAVs are stored.

    Returns:
        Path to the ``.wav`` file (either original or converted).
    """
    if path.suffix.lower() == ".wav":
        return path

    wav_path = path.with_suffix(".wav")
    codec = _get_audio_codec(path)
    logger.info(
        "Converting %s (codec=%s) to WAV: %s", path.name, codec, wav_path.name
    )

    if _convert_to_wav(path, wav_path):
        # Delete original non-wav after successful conversion
        try:
            path.unlink()
            logger.debug("Deleted original non-WAV file: %s", path)
        except OSError as exc:
            logger.warning("Could not delete original file %s: %s", path, exc)
        return wav_path

    # Conversion failed — keep the original
    logger.warning("Conversion failed; keeping original file: %s", path)
    return path


def _acquire_local(source: str, raw_dir: Path) -> AcquireResult:
    """Copy a local file into the raw directory.

    Args:
        source: Local file-system path.
        raw_dir: Target directory.

    Returns:
        An :class:`AcquireResult`.
    """
    src_path = Path(source).resolve()
    dest_path = raw_dir / src_path.name

    # Idempotency: already in raw_dir?
    if dest_path.exists():
        logger.info("Local file already in raw dir, skipping: %s", dest_path)
        duration = _get_audio_duration(dest_path)
        return AcquireResult(
            source_url=source,
            output_path=dest_path,
            duration_seconds=duration,
            file_size_bytes=dest_path.stat().st_size,
            skipped=True,
            error=None,
        )

    logger.info("Copying local file: %s → %s", src_path, dest_path)
    try:
        shutil.copy2(str(src_path), str(dest_path))
    except OSError as exc:
        error_msg = f"Failed to copy {src_path}: {exc}"
        logger.error(error_msg)
        append_failed(_FAILED_FILE, source)
        return AcquireResult(
            source_url=source,
            output_path=Path(""),
            duration_seconds=0.0,
            file_size_bytes=0,
            skipped=False,
            error=error_msg,
        )

    # Ensure WAV format
    dest_path = _ensure_wav(dest_path, raw_dir)

    duration = _get_audio_duration(dest_path)
    file_size = dest_path.stat().st_size

    codec = _get_audio_codec(dest_path)
    logger.info(
        "Copied: %s | codec=%s | duration=%.1fs | size=%d bytes",
        dest_path.name,
        codec,
        duration,
        file_size,
    )

    return AcquireResult(
        source_url=source,
        output_path=dest_path,
        duration_seconds=duration,
        file_size_bytes=file_size,
        skipped=False,
        error=None,
    )


def acquire_single(source: str, raw_dir: Path) -> AcquireResult:
    """Acquire a single source — URL or local path.

    Args:
        source: A URL (YouTube, etc.) or a local file path.
        raw_dir: Directory to save/copy files into.

    Returns:
        An :class:`AcquireResult`.
    """
    if _is_local_path(source):
        return _acquire_local(source, raw_dir)
    return _download_youtube(source, raw_dir)


def _parse_batch_file(batch_path: Path) -> List[str]:
    """Read a batch file and return non-blank, non-comment lines.

    Lines starting with ``#`` are treated as comments and skipped.

    Args:
        batch_path: Path to the batch text file.

    Returns:
        List of source strings (URLs or local paths).
    """
    sources: List[str] = []
    with open(batch_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                sources.append(stripped)
    logger.info("Batch file loaded: %d sources from %s", len(sources), batch_path)
    return sources


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run(
    url: Optional[str] = None, batch_file: Optional[Path] = None
) -> List[AcquireResult]:
    """Execute the acquisition stage.

    Processes a single URL, a batch file, or both. At least one of
    *url* or *batch_file* must be provided.

    Args:
        url: A single URL or local path to acquire.
        batch_file: Path to a text file with one URL/path per line.

    Returns:
        A list of :class:`AcquireResult` for each input.
    """
    raw_dir = Path(cfg.paths.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    sources: List[str] = []

    if url:
        sources.append(url)

    if batch_file:
        if not batch_file.exists():
            logger.error("Batch file not found: %s", batch_file)
            return []
        sources.extend(_parse_batch_file(batch_file))

    if not sources:
        logger.warning("No sources provided for acquisition. Nothing to do.")
        return []

    results: List[AcquireResult] = []
    for idx, source in enumerate(sources, 1):
        logger.info("━━━ Acquiring %d/%d: %s", idx, len(sources), source)
        result = acquire_single(source, raw_dir)
        results.append(result)

        if result.error:
            logger.error("  ✘ Failed: %s", result.error)
        elif result.skipped:
            logger.info("  ↩ Skipped (already exists)")
        else:
            logger.info(
                "  ✔ Done: %s (%.1fs, %d bytes)",
                result.output_path.name,
                result.duration_seconds,
                result.file_size_bytes,
            )

    succeeded = sum(1 for r in results if not r.error)
    failed = sum(1 for r in results if r.error)
    skipped = sum(1 for r in results if r.skipped)
    logger.info(
        "Acquisition complete: %d succeeded, %d failed, %d skipped",
        succeeded,
        failed,
        skipped,
    )

    return results
