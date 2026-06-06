# VoxPipeline

**End-to-End Speech Data Acquisition & Annotation System**

VoxPipeline is a production-grade pipeline that acquires audio/video content,
preprocesses it to model-ready format, runs speaker diarization, classifies
emotion and speaking style per segment, and outputs structured JSON/CSV
annotation files ready for TTS model training. It is designed to mirror the
speech data infrastructure powering large-scale dubbing pipelines.

---

## Architecture

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Stage 1     │    │  Stage 2     │    │  Stage 3     │    │  Stage 4     │    │  Stage 5     │
│  ACQUIRE     │───▶│  PREPROCESS  │───▶│  DIARIZE     │───▶│  TAG EMOTION │───▶│  EXPORT      │
│              │    │              │    │              │    │              │    │              │
│ yt-dlp       │    │ librosa      │    │ pyannote     │    │ wav2vec2     │    │ pandas       │
│ ffmpeg       │    │ soundfile    │    │ speaker-dia  │    │ librosa      │    │ JSON/CSV     │
│              │    │              │    │              │    │ (acoustics)  │    │              │
│ YouTube/     │    │ 16kHz mono   │    │ RTTM files   │    │ Emotion      │    │ manifest     │
│ local files  │    │ silence trim │    │ Segment WAVs │    │ Style tags   │    │ run report   │
│ → data/raw/  │    │ peak-norm    │    │              │    │              │    │              │
│              │    │ → processed/ │    │ → diarized/  │    │ → tagged/    │    │ → output/    │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

## Project Structure

```
voxpipeline/
├── config.yaml             ← all tuneable values
├── config.py               ← loads config.yaml, typed dataclass
├── pipeline.py             ← CLI entry point
├── stages/
│   ├── acquire.py          ← Stage 1: download/copy audio
│   ├── preprocess.py       ← Stage 2: resample, trim, normalise
│   ├── diarize.py          ← Stage 3: speaker diarization
│   ├── tag_emotion.py      ← Stage 4: emotion & style tagging
│   └── export.py           ← Stage 5: manifest & report
├── utils/
│   ├── logger.py           ← centralised logging
│   ├── file_utils.py       ← idempotency helpers
│   └── audio_utils.py      ← shared audio helpers
├── data/
│   ├── raw/                ← downloaded audio/video
│   ├── processed/          ← resampled WAV files
│   ├── diarized/           ← RTTM + segment WAVs
│   ├── tagged/             ← per-segment emotion JSONs
│   └── output/             ← final manifests
├── logs/                   ← one .log file per stage
├── tests/
│   └── test_config.py
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/voxpipeline.git
cd voxpipeline

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (For diarization) Set your HuggingFace token
export HF_TOKEN="hf_your_token_here"
```

### System Dependencies

- **FFmpeg** — required for audio conversion (`brew install ffmpeg` or `apt install ffmpeg`)
- **Python 3.10+**

## Usage

```bash
# Run the full pipeline
python pipeline.py --stage all

# Run a single stage
python pipeline.py --stage acquire --url https://www.youtube.com/watch?v=EXAMPLE
python pipeline.py --stage preprocess
python pipeline.py --stage diarize
python pipeline.py --stage tag_emotion
python pipeline.py --stage export

# Batch acquisition from a file of URLs
python pipeline.py --stage acquire --batch urls.txt

# Dry run — see what would be processed
python pipeline.py --stage all --dry-run
```

## Running Tests

```bash
# Unit tests (no GPU / network required)
python -m pytest tests/ -m "not integration" -v

# Integration tests (downloads a sample file, requires network)
python -m pytest tests/ -m integration -v
```

## Designed For

This project is designed to match the speech data infrastructure at
**Sarvam AI**, which powers their dubbing pipeline. Each stage maps directly
to a component in production-grade speech data acquisition systems:

| Pipeline Stage | Sarvam Equivalent |
|---|---|
| **Acquire** | Content ingestion from YouTube / broadcast sources |
| **Preprocess** | Audio normalisation for ASR/TTS input requirements |
| **Diarize** | Multi-speaker segmentation for dubbing alignment |
| **Tag Emotion** | Prosody & emotion labelling for expressive TTS |
| **Export** | Structured annotation manifests for model training |

---

**Python 3.10+** · **License: MIT** · **5-Stage Pipeline**
