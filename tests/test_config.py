"""
tests/test_config.py — Validates config.yaml loading and typed access.
"""

from __future__ import annotations

from config import cfg, PipelineConfig


class TestConfigLoading:
    """Ensure config.yaml is parsed into a valid PipelineConfig."""

    def test_cfg_is_pipeline_config(self) -> None:
        """Singleton `cfg` must be a PipelineConfig instance."""
        assert isinstance(cfg, PipelineConfig)

    def test_audio_sample_rate(self) -> None:
        """Target sample rate must be 16 000 Hz."""
        assert cfg.audio.target_sample_rate == 16000

    def test_audio_channels(self) -> None:
        """Target channels must be 1 (mono)."""
        assert cfg.audio.target_channels == 1

    def test_audio_min_segment_duration(self) -> None:
        """Minimum segment duration must be 0.5 s."""
        assert cfg.audio.min_segment_duration == 0.5

    def test_audio_silence_threshold(self) -> None:
        """Silence threshold must be –40 dB."""
        assert cfg.audio.silence_threshold_db == -40

    def test_diarization_model_name(self) -> None:
        """Diarization model must be the pyannote model string."""
        assert cfg.diarization.model == "pyannote/speaker-diarization-3.1"

    def test_emotion_confidence_threshold(self) -> None:
        """Emotion confidence threshold must be 0.4."""
        assert cfg.emotion.confidence_threshold == 0.4

    def test_pipeline_retries(self) -> None:
        """Max retries must be 3."""
        assert cfg.pipeline.max_retries == 3

    def test_all_paths_non_empty(self) -> None:
        """Every path string in PathsConfig must be non-empty."""
        for field_name in (
            "raw_dir",
            "processed_dir",
            "diarized_dir",
            "tagged_dir",
            "output_dir",
            "logs_dir",
        ):
            value = getattr(cfg.paths, field_name)
            assert isinstance(value, str), f"{field_name} is not a string"
            assert len(value) > 0, f"{field_name} is empty"

    def test_repr_is_readable(self) -> None:
        """repr(cfg) should be a multi-line human-readable string."""
        text = repr(cfg)
        assert "PipelineConfig(" in text
        assert "audio=" in text
