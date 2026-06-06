"""
pipeline.py — CLI entry point for VoxPipeline.

Run all stages or a single named stage::

    python pipeline.py --stage all
    python pipeline.py --stage acquire --url <URL>
    python pipeline.py --stage preprocess
    python pipeline.py --stage diarize
    python pipeline.py --stage tag_emotion
    python pipeline.py --stage export
    python pipeline.py --stage all --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import cfg
from utils.logger import get_logger

logger = get_logger("pipeline")

# Stage names in execution order
STAGE_ORDER = ["acquire", "preprocess", "diarize", "tag_emotion", "export"]


def _ensure_directories() -> None:
    """Create all data and log directories defined in the config."""
    for attr in (
        cfg.paths.raw_dir,
        cfg.paths.processed_dir,
        cfg.paths.diarized_dir,
        cfg.paths.tagged_dir,
        cfg.paths.output_dir,
        cfg.paths.logs_dir,
    ):
        Path(attr).mkdir(parents=True, exist_ok=True)
    # Segments sub-directory for diarization
    (Path(cfg.paths.diarized_dir) / "segments").mkdir(parents=True, exist_ok=True)


def run_stage(
    stage_name: str,
    *,
    url: str | None = None,
    batch_file: str | None = None,
    dry_run: bool = False,
) -> None:
    """Dispatch to the appropriate stage module.

    Args:
        stage_name: One of the names in :data:`STAGE_ORDER`.
        url: Optional URL for the acquire stage.
        batch_file: Optional batch-file path for the acquire stage.
        dry_run: If *True*, log what would be processed and return.
    """
    if dry_run:
        logger.info("[DRY-RUN] Would execute stage: %s", stage_name)
        return

    logger.info("▶ Starting stage: %s", stage_name)

    if stage_name == "acquire":
        from stages.acquire import run as acquire_run

        batch_path = Path(batch_file) if batch_file else None
        acquire_run(url=url, batch_file=batch_path)

    elif stage_name == "preprocess":
        from stages.preprocess import run as preprocess_run

        preprocess_run()

    elif stage_name == "diarize":
        from stages.diarize import run as diarize_run

        diarize_run()

    elif stage_name == "tag_emotion":
        from stages.tag_emotion import run as tag_run

        tag_run()

    elif stage_name == "export":
        from stages.export import run as export_run

        export_run()

    else:
        logger.error("Unknown stage: %s", stage_name)
        sys.exit(1)

    logger.info("✔ Completed stage: %s", stage_name)


def main() -> None:
    """Parse CLI arguments and run the requested stage(s)."""
    parser = argparse.ArgumentParser(
        prog="voxpipeline",
        description="VoxPipeline — End-to-End Speech Data Acquisition & Annotation",
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=STAGE_ORDER + ["all"],
        help="Stage to run. Use 'all' to run the full pipeline.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Single URL or local path for the acquire stage.",
    )
    parser.add_argument(
        "--batch",
        default=None,
        dest="batch_file",
        help="Path to a batch file with one URL/path per line.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print what would be processed without executing.",
    )

    args = parser.parse_args()
    _ensure_directories()

    stages_to_run = STAGE_ORDER if args.stage == "all" else [args.stage]

    logger.info(
        "═══════════════════════════════════════════════════════════════"
    )
    logger.info("VoxPipeline — starting (%s)", ", ".join(stages_to_run))
    logger.info(
        "═══════════════════════════════════════════════════════════════"
    )

    for stage in stages_to_run:
        run_stage(
            stage,
            url=args.url,
            batch_file=args.batch_file,
            dry_run=args.dry_run,
        )

    logger.info("═══ Pipeline finished ═══")


if __name__ == "__main__":
    main()
