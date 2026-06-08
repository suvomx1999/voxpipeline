"""
stages/export.py — Stage 5: Structured output & manifest generation.

Aggregates all per-segment tag JSONs into a master manifest (JSON + CSV)
and produces a human-readable run report with ASCII bar charts.

Outputs:
  - data/output/manifest.json  — full manifest with metadata header
  - data/output/manifest.csv   — flat CSV for quick inspection
  - data/output/run_report.txt — human-readable pipeline summary
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from config import cfg
from utils.file_utils import output_exists
from utils.logger import get_logger

logger = get_logger("export")

# CSV column order
_CSV_COLUMNS = [
    "file_stem",
    "segment_index",
    "speaker_id",
    "start_seconds",
    "end_seconds",
    "duration_seconds",
    "emotion",
    "emotion_score",
    "confidence_flag",
    "speaking_style",
    "energy_rms",
    "pitch_mean_hz",
    "segment_wav_path",
]


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------


def _collect_tagged_records(tagged_dir: Path) -> List[Dict[str, Any]]:
    """Collect all per-segment JSON files from the tagged directory.

    Walks ``data/tagged/<file_stem>/<segment>.json`` and loads each file.
    Records are sorted by ``file_stem`` then ``start_seconds``.

    Args:
        tagged_dir: Path to the tagged directory.

    Returns:
        Sorted list of record dicts.
    """
    records: List[Dict[str, Any]] = []

    if not tagged_dir.exists():
        logger.warning("Tagged directory does not exist: %s", tagged_dir)
        return records

    for stem_dir in sorted(tagged_dir.iterdir()):
        if not stem_dir.is_dir():
            continue
        for json_file in sorted(stem_dir.glob("*.json")):
            try:
                with open(json_file, "r", encoding="utf-8") as fh:
                    record = json.load(fh)
                records.append(record)
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Failed to read %s: %s", json_file, exc)

    # Sort by file_stem, then start_seconds
    records.sort(
        key=lambda r: (
            r.get("file_stem", ""),
            r.get("start_seconds", 0.0),
        )
    )

    logger.info("Collected %d tagged records from %s", len(records), tagged_dir)
    return records


def _collect_diarized_metadata(diarized_dir: Path) -> List[Dict[str, Any]]:
    """Collect segment metadata from diarized *_segments.json files.

    Used to supplement tagged records with segment WAV paths when the
    tagged JSON does not include them.

    Args:
        diarized_dir: Path to the diarized directory.

    Returns:
        List of segment metadata dicts.
    """
    all_segments: List[Dict[str, Any]] = []

    if not diarized_dir.exists():
        return all_segments

    for meta_file in sorted(diarized_dir.glob("*_segments.json")):
        try:
            with open(meta_file, "r", encoding="utf-8") as fh:
                segments = json.load(fh)
            all_segments.extend(segments)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read %s: %s", meta_file, exc)

    return all_segments


# ---------------------------------------------------------------------------
# Manifest generation
# ---------------------------------------------------------------------------


def _build_metadata(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the top-level metadata object for the manifest.

    Args:
        records: List of tagged segment records.

    Returns:
        Metadata dict with summary statistics.
    """
    emotion_counter: Counter = Counter()
    style_counter: Counter = Counter()
    confidence_counter: Counter = Counter()
    speakers: set = set()
    source_files: set = set()
    total_duration = 0.0

    for r in records:
        emotion_counter[r.get("emotion", "unknown")] += 1
        style_counter[r.get("speaking_style", "unknown")] += 1
        confidence_counter[r.get("confidence_flag", "unknown")] += 1
        speakers.add(r.get("speaker_id", ""))
        source_files.add(r.get("file_stem", ""))
        total_duration += r.get("duration_seconds", 0.0)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_segments": len(records),
        "total_speakers": len(speakers),
        "total_duration_seconds": round(total_duration, 2),
        "emotion_distribution": dict(emotion_counter.most_common()),
        "style_distribution": dict(style_counter.most_common()),
        "confidence_flag_distribution": dict(confidence_counter.most_common()),
        "source_files": sorted(source_files),
    }


def write_manifest_json(
    records: List[Dict[str, Any]], output_path: Path
) -> Dict[str, Any]:
    """Write the master manifest JSON file.

    Structure::

        {
          "metadata": { ... },
          "segments": [ ... ]
        }

    Args:
        records: Sorted list of tagged segment records.
        output_path: Path to write ``manifest.json``.

    Returns:
        The metadata dict that was written.
    """
    metadata = _build_metadata(records)
    manifest = {
        "metadata": metadata,
        "segments": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    logger.info("Wrote manifest JSON: %s (%d segments)", output_path, len(records))
    return metadata


def write_manifest_csv(
    records: List[Dict[str, Any]], output_path: Path
) -> None:
    """Write the manifest CSV file for quick inspection.

    Columns are defined by :data:`_CSV_COLUMNS`.

    Args:
        records: Sorted list of tagged segment records.
        output_path: Path to write ``manifest.csv``.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=_CSV_COLUMNS,
            extrasaction="ignore",  # ignore extra keys in records
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    logger.info("Wrote manifest CSV: %s (%d rows)", output_path, len(records))


# ---------------------------------------------------------------------------
# Run report
# ---------------------------------------------------------------------------


def _ascii_bar(count: int, max_count: int, bar_width: int = 30) -> str:
    """Create an ASCII bar using █ blocks.

    Args:
        count: Value for this bar.
        max_count: Maximum value across all bars (for scaling).
        bar_width: Maximum width in characters.

    Returns:
        String of █ characters proportional to count/max_count.
    """
    if max_count == 0:
        return ""
    width = int((count / max_count) * bar_width)
    return "█" * max(width, 1) if count > 0 else ""


def write_run_report(
    records: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    output_path: Path,
    failed_files_path: Path | None = None,
) -> None:
    """Write a human-readable pipeline run report.

    Includes:
    - Run timestamp and summary statistics
    - Per-file processing table
    - Emotion distribution with ASCII bar chart
    - Style distribution with ASCII bar chart
    - Failed files list
    - Top 3 longest and shortest segments

    Args:
        records: Sorted list of tagged segment records.
        metadata: Metadata dict from :func:`_build_metadata`.
        output_path: Path to write ``run_report.txt``.
        failed_files_path: Optional path to ``failed_files.txt``.
    """
    lines: List[str] = []

    # --- Header ---
    lines.append("=" * 72)
    lines.append("VoxPipeline — Run Report")
    lines.append("=" * 72)
    lines.append(f"Generated: {metadata.get('generated_at', 'N/A')}")
    lines.append(f"Total segments: {metadata.get('total_segments', 0)}")
    lines.append(f"Total speakers: {metadata.get('total_speakers', 0)}")
    lines.append(
        f"Total duration: {metadata.get('total_duration_seconds', 0.0):.2f}s"
    )
    lines.append("")

    # --- Per-file table ---
    lines.append("-" * 72)
    lines.append("Files Processed")
    lines.append("-" * 72)

    # Group records by file_stem
    file_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        stem = r.get("file_stem", "unknown")
        file_groups.setdefault(stem, []).append(r)

    header = f"{'Filename':<30} {'Duration':>10} {'Speakers':>10} {'Segments':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for stem in sorted(file_groups):
        group = file_groups[stem]
        total_dur = sum(r.get("duration_seconds", 0.0) for r in group)
        n_speakers = len(set(r.get("speaker_id", "") for r in group))
        n_segments = len(group)
        lines.append(
            f"{stem:<30} {total_dur:>9.2f}s {n_speakers:>10} {n_segments:>10}"
        )
    lines.append("")

    # --- Emotion distribution ---
    lines.append("-" * 72)
    lines.append("Emotion Distribution")
    lines.append("-" * 72)

    emotion_dist = metadata.get("emotion_distribution", {})
    if emotion_dist:
        max_count = max(emotion_dist.values())
        for label, count in sorted(
            emotion_dist.items(), key=lambda x: -x[1]
        ):
            bar = _ascii_bar(count, max_count)
            lines.append(f"  {label:<15} {bar} {count}")
    else:
        lines.append("  (no data)")
    lines.append("")

    # --- Style distribution ---
    lines.append("-" * 72)
    lines.append("Speaking Style Distribution")
    lines.append("-" * 72)

    style_dist = metadata.get("style_distribution", {})
    if style_dist:
        max_count = max(style_dist.values())
        for label, count in sorted(
            style_dist.items(), key=lambda x: -x[1]
        ):
            bar = _ascii_bar(count, max_count)
            lines.append(f"  {label:<15} {bar} {count}")
    else:
        lines.append("  (no data)")
    lines.append("")

    # --- Confidence distribution ---
    lines.append("-" * 72)
    lines.append("Confidence Flag Distribution")
    lines.append("-" * 72)

    conf_dist = metadata.get("confidence_flag_distribution", {})
    if conf_dist:
        max_count = max(conf_dist.values())
        for label, count in sorted(
            conf_dist.items(), key=lambda x: -x[1]
        ):
            bar = _ascii_bar(count, max_count)
            lines.append(f"  {label:<15} {bar} {count}")
    else:
        lines.append("  (no data)")
    lines.append("")

    # --- Top 3 longest and shortest segments ---
    if records:
        sorted_by_dur = sorted(
            records, key=lambda r: r.get("duration_seconds", 0.0)
        )
        lines.append("-" * 72)
        lines.append("Top 3 Longest Segments")
        lines.append("-" * 72)
        for r in reversed(sorted_by_dur[-3:]):
            lines.append(
                f"  {r.get('file_stem', '?')} / {r.get('speaker_id', '?')} "
                f"seg#{r.get('segment_index', '?')} — "
                f"{r.get('duration_seconds', 0.0):.2f}s "
                f"[{r.get('emotion', '?')}, {r.get('speaking_style', '?')}]"
            )
        lines.append("")

        lines.append("-" * 72)
        lines.append("Top 3 Shortest Segments")
        lines.append("-" * 72)
        for r in sorted_by_dur[:3]:
            lines.append(
                f"  {r.get('file_stem', '?')} / {r.get('speaker_id', '?')} "
                f"seg#{r.get('segment_index', '?')} — "
                f"{r.get('duration_seconds', 0.0):.2f}s "
                f"[{r.get('emotion', '?')}, {r.get('speaking_style', '?')}]"
            )
        lines.append("")

    # --- Failed files ---
    lines.append("-" * 72)
    lines.append("Failed Files")
    lines.append("-" * 72)

    failed_path = failed_files_path or Path("failed_files.txt")
    if failed_path.exists():
        failed_content = failed_path.read_text(encoding="utf-8").strip()
        if failed_content:
            for fail_line in failed_content.split("\n"):
                lines.append(f"  ✘ {fail_line}")
        else:
            lines.append("  (none)")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("=" * 72)
    lines.append("End of report")
    lines.append("=" * 72)

    report_text = "\n".join(lines)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report_text)

    logger.info("Wrote run report: %s", output_path)
    return report_text


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run() -> None:
    """Execute the export stage — build manifest and run report.

    Reads tagged JSONs from ``data/tagged/`` and segment metadata from
    ``data/diarized/``, merges them, and writes to ``data/output/``.
    """
    tagged_dir = Path(cfg.paths.tagged_dir)
    diarized_dir = Path(cfg.paths.diarized_dir)
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Collect tagged records ---
    records = _collect_tagged_records(tagged_dir)

    if not records:
        # Try to build records from diarized metadata (if tagging was skipped)
        logger.warning(
            "No tagged records found. Checking diarized metadata..."
        )
        diarized_meta = _collect_diarized_metadata(diarized_dir)
        if diarized_meta:
            # Use diarized metadata as bare records (no emotion data)
            for seg in diarized_meta:
                records.append({
                    "file_stem": seg.get("file_stem", ""),
                    "segment_index": seg.get("segment_index", 0),
                    "speaker_id": seg.get("speaker_id", ""),
                    "start_seconds": seg.get("start_seconds", 0.0),
                    "end_seconds": seg.get("end_seconds", 0.0),
                    "duration_seconds": seg.get("duration_seconds", 0.0),
                    "emotion": "untagged",
                    "emotion_score": 0.0,
                    "emotion_scores_all": {},
                    "speaking_style": "unknown",
                    "energy_rms": 0.0,
                    "pitch_mean_hz": 0.0,
                    "speech_rate_proxy": 0.0,
                    "confidence_flag": "untagged",
                    "segment_wav_path": seg.get("segment_wav_path", ""),
                })
            records.sort(
                key=lambda r: (
                    r.get("file_stem", ""),
                    r.get("start_seconds", 0.0),
                )
            )

    if not records:
        logger.warning(
            "No records to export. Run previous stages first."
        )
        return

    # --- Ensure segment_wav_path is populated ---
    # Tagged records may not have segment_wav_path — fill from diarized metadata
    diarized_meta = _collect_diarized_metadata(diarized_dir)
    seg_path_map: Dict[tuple, str] = {}
    for seg in diarized_meta:
        key = (
            seg.get("file_stem", ""),
            seg.get("segment_index", 0),
        )
        seg_path_map[key] = seg.get("segment_wav_path", "")

    for record in records:
        if not record.get("segment_wav_path"):
            key = (
                record.get("file_stem", ""),
                record.get("segment_index", 0),
            )
            record["segment_wav_path"] = seg_path_map.get(key, "")

    # --- Write outputs ---
    manifest_json_path = output_dir / "manifest.json"
    manifest_csv_path = output_dir / "manifest.csv"
    report_path = output_dir / "run_report.txt"

    metadata = write_manifest_json(records, manifest_json_path)
    write_manifest_csv(records, manifest_csv_path)
    write_run_report(records, metadata, report_path)

    logger.info(
        "Export complete: %d segments → %s, %s, %s",
        len(records),
        manifest_json_path.name,
        manifest_csv_path.name,
        report_path.name,
    )
