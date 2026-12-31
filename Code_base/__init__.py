"""
Helmet Violation Detection System - Main Package.
"""

__version__ = "1.0.0"
__author__ = "Helmet Detection Team"

# Main modules
from .config import load_config, get_config, reload_config

# Detection
from .detection import Detector, Detection, create_detector_from_config

# Video
from .video import (
    VideoSource,
    FileVideoSource,
    WebcamSource,
    RTSPSource,
    create_video_source,
    VideoRecorder,
    EventClipRecorder,
    FrameProcessor,
    process_video
)

# Tracking
from .tracking import (
    Track,
    TrackManager,
    run_tracking_inference,
    parse_tracking_results
)

# Association
from .association import (
    RiderBikeAssociation,
    PlateBikeAssociation,
    associate_rider_bike,
    associate_plate_bike,
    calculate_iou,
    calculate_iou_batch
)

# Violation
from .violation import ViolationEngine, ViolationEvent, create_violation_engine

__all__ = [
    # Config
    "load_config",
    "get_config",
    "reload_config",
    # Detection
    "Detector",
    "Detection",
    "create_detector_from_config",
    # Video
    "VideoSource",
    "FileVideoSource",
    "WebcamSource",
    "RTSPSource",
    "create_video_source",
    "VideoRecorder",
    "EventClipRecorder",
    "FrameProcessor",
    "process_video",
    # Tracking
    "Track",
    "TrackManager",
    "run_tracking_inference",
    "parse_tracking_results",
    # Association
    "RiderBikeAssociation",
    "PlateBikeAssociation",
    "associate_rider_bike",
    "associate_plate_bike",
    "calculate_iou",
    "calculate_iou_batch",
    # Violation
    "ViolationEngine",
    "ViolationEvent",
    "create_violation_engine",
]