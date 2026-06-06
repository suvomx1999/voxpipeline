"""
config.py — Loads config.yaml and exposes a typed PipelineConfig dataclass.

Usage:
    from config import cfg
    print(cfg.audio.target_sample_rate)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


# ---------------------------------------------------------------------------
# Nested dataclasses — one per config section
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PathsConfig:
    """File-system paths used across all stages."""

    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    diarized_dir: str = "data/diarized"
    tagged_dir: str = "data/tagged"
    output_dir: str = "data/output"
    logs_dir: str = "logs"


@dataclass(frozen=True)
class AudioConfig:
    """Audio normalisation parameters."""

    target_sample_rate: int = 16000
    target_channels: int = 1
    min_segment_duration: float = 0.5
    silence_threshold_db: int = -40


@dataclass(frozen=True)
class DiarizationConfig:
    """Speaker-diarization model and constraints."""

    model: str = "pyannote/speaker-diarization-3.1"
    min_speakers: int = 1
    max_speakers: int = 10


@dataclass(frozen=True)
class EmotionConfig:
    """Emotion/style tagging model and thresholds."""

    model: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    batch_size: int = 8
    confidence_threshold: float = 0.4


@dataclass(frozen=True)
class PipelineRunConfig:
    """Retry / resilience knobs for external calls."""

    max_retries: int = 3
    retry_delay_seconds: int = 5


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration aggregating every section."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    pipeline: PipelineRunConfig = field(default_factory=PipelineRunConfig)

    def __repr__(self) -> str:
        lines = [
            "PipelineConfig(",
            f"  paths={self.paths!r},",
            f"  audio={self.audio!r},",
            f"  diarization={self.diarization!r},",
            f"  emotion={self.emotion!r},",
            f"  pipeline={self.pipeline!r}",
            ")",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _resolve_config_path() -> Path:
    """Return the absolute path to config.yaml.

    Resolution order:
      1. ``VOXPIPELINE_CONFIG`` environment variable
      2. ``config.yaml`` adjacent to *this* file
    """
    env_path = os.environ.get("VOXPIPELINE_CONFIG")
    if env_path:
        return Path(env_path).resolve()
    return Path(__file__).resolve().parent / "config.yaml"


def load_config(config_path: Optional[Path] = None) -> PipelineConfig:
    """Load *config.yaml* and return a fully-typed :class:`PipelineConfig`.

    Args:
        config_path: Explicit path override.  Falls back to
            :func:`_resolve_config_path` when *None*.

    Returns:
        A frozen :class:`PipelineConfig` instance.
    """
    path = config_path or _resolve_config_path()

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            "Set VOXPIPELINE_CONFIG or place config.yaml next to config.py."
        )

    with open(path, "r", encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh)

    return PipelineConfig(
        paths=PathsConfig(**raw.get("paths", {})),
        audio=AudioConfig(**raw.get("audio", {})),
        diarization=DiarizationConfig(**raw.get("diarization", {})),
        emotion=EmotionConfig(**raw.get("emotion", {})),
        pipeline=PipelineRunConfig(**raw.get("pipeline", {})),
    )


# ---------------------------------------------------------------------------
# Module-level singleton — imported as ``from config import cfg``
# ---------------------------------------------------------------------------

cfg: PipelineConfig = load_config()
