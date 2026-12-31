"""
Command-line interface for Helmet Violation Detection System.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
from typing import Optional

from settings import load_config, get_logging_config
from video.runner import process_video


def setup_logging(level: str = "INFO") -> None:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("helmet_detection.log")
        ]
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Helmet Violation Detection System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input source (required)
    parser.add_argument(
        "--source", "-s",
        required=True,
        help="Video source: file path, camera index (0, 1, ...), or RTSP URL"
    )

    # Output options
    parser.add_argument(
        "--output", "-o",
        help="Output video file path (default: auto-generated in runtime_data/recordings)"
    )

    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable recording annotated output video"
    )

    # Display options
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview window"
    )

    # Model options
    parser.add_argument(
        "--model",
        help="Path to model checkpoint (overrides config)"
    )

    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.25,
        help="Detection confidence threshold"
    )

    parser.add_argument(
        "--image-size", "-i",
        type=int,
        default=512,
        help="Inference image size"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device"
    )

    # Processing options
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=1,
        help="Process every N frames (1 = all frames)"
    )

    # Feature flags
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable object tracking"
    )

    parser.add_argument(
        "--no-association",
        action="store_true",
        help="Disable rider-bike and plate-bike association"
    )

    parser.add_argument(
        "--no-violation",
        action="store_true",
        help="Disable violation detection"
    )

    parser.add_argument(
        "--no-evidence",
        action="store_true",
        help="Disable evidence capture"
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR on number plates"
    )

    parser.add_argument(
        "--no-dataset",
        action="store_true",
        help="Disable dataset collection"
    )

    # Config options
    parser.add_argument(
        "--config",
        help="Path to configuration file"
    )

    # Logging
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # Load configuration
    if args.config:
        load_config(args.config)
    else:
        # Try default config location
        default_config = Path(__file__).parent.parent / "config.yaml"
        if default_config.exists():
            load_config(default_config)
        else:
            logger.warning("No configuration file found, using defaults")

    # Override config with command-line arguments
    if args.model:
        import config
        config.get_config()["model"]["path"] = args.model

    # Parse source (could be int for webcam)
    source = args.source
    if source.isdigit():
        source = int(source)

    logger.info(f"Starting detection on source: {source}")
    logger.info(f"Model: {args.model or 'from config'}")
    logger.info(f"Confidence: {args.confidence}")
    logger.info(f"Image size: {args.image_size}")
    logger.info(f"Show preview: {args.show}")
    logger.info(f"Record output: {not args.no_record}")
    logger.info(f"Tracking: {not args.no_tracking}")
    logger.info(f"Association: {not args.no_association}")
    logger.info(f"Violation detection: {not args.no_violation}")
    logger.info(f"Evidence capture: {not args.no_evidence}")
    logger.info(f"OCR: {args.ocr}")
    logger.info(f"Dataset collection: {not args.no_dataset}")

    try:
        # Run processing
        stats = process_video(
            source=source,
            output_path=args.output,
            show_preview=args.show,
            record_output=not args.no_record,
            confidence=args.confidence,
            image_size=args.image_size,
            process_every_n_frames=args.skip_frames,
            enable_tracking=not args.no_tracking,
            enable_association=not args.no_association,
            enable_violation_detection=not args.no_violation,
            enable_evidence_capture=not args.no_evidence,
            enable_ocr=args.ocr,
            enable_dataset_collection=not args.no_dataset
        )

        # Print summary
        logger.info("=" * 50)
        logger.info("PROCESSING COMPLETE")
        logger.info("=" * 50)
        logger.info(f"Source: {stats['source_id']}")
        logger.info(f"Total frames: {stats['total_frames']}")
        logger.info(f"Processed frames: {stats['processed_frames']}")
        logger.info(f"Elapsed time: {stats['elapsed_seconds']:.2f}s")
        logger.info(f"Average FPS: {stats['average_fps']:.2f}")
        logger.info(f"Inference FPS: {stats['average_inference_fps']:.2f}")
        logger.info(f"Model: {stats['model_info'].get('model_name', 'unknown')}")

        # Print violation statistics if available
        if "violations_detected" in stats:
            logger.info(f"Violations detected: {stats['violations_detected']}")
            logger.info(f"Active candidates: {stats['active_candidates']}")

        # Print dataset statistics if available
        if "dataset_stats" in stats:
            ds = stats["dataset_stats"]
            logger.info(f"Dataset - Total: {ds['total']}, Pending: {ds['pending']}, "
                       f"Approved: {ds['approved']}, Rejected: {ds['rejected']}, Uncertain: {ds['uncertain']}")

        return 0

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())