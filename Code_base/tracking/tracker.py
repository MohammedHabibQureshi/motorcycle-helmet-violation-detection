"""
Tracking module for Helmet Violation Detection System.
Integrates ByteTrack/BoT-SORT tracking with Ultralytics.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from detection.detector import Detection
from settings import get_tracking_config


logger = logging.getLogger(__name__)


class Track:
    """Track object representing a tracked detection over time."""

    def __init__(
        self,
        track_id: int,
        class_id: int,
        bbox_xyxy: List[float],
        confidence: float,
        frame_index: int
    ):
        self.track_id = track_id
        self.class_id = class_id
        self.bbox_xyxy = bbox_xyxy  # [x1, y1, x2, y2]
        self.confidence = confidence
        self.frame_index = frame_index
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.history: List[Dict[str, Any]] = [{
            "bbox": bbox_xyxy,
            "confidence": confidence,
            "frame_index": frame_index
        }]

    def update(self, bbox_xyxy: List[float], confidence: float, frame_index: int) -> None:
        """Update track with new detection."""
        self.bbox_xyxy = bbox_xyxy
        self.confidence = confidence
        self.frame_index = frame_index
        self.age += 1
        self.hits += 1
        self.time_since_update = 0
        self.history.append({
            "bbox": bbox_xyxy,
            "confidence": confidence,
            "frame_index": frame_index
        })

    def mark_missed(self) -> None:
        """Mark track as missed in current frame."""
        self.time_since_update += 1
        self.age += 1

    def get_center(self) -> tuple:
        """Get center point of bounding box."""
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "bbox_xyxy": self.bbox_xyxy,
            "confidence": self.confidence,
            "frame_index": self.frame_index,
            "age": self.age,
            "hits": self.hits,
            "time_since_update": self.time_since_update
        }


class TrackManager:
    """Manages tracks for a specific class."""

    def __init__(self, class_id: int, max_age: int = 30, min_hits: int = 3):
        self.class_id = class_id
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: List[Detection], frame_index: int) -> List[Track]:
        """
        Update tracks with new detections using simple IoU matching.
        Note: For production, use Ultralytics built-in ByteTrack/BoT-SORT.
        """
        # This is a placeholder - actual implementation uses Ultralytics tracker
        # This class provides the track management interface
        pass

    def get_active_tracks(self) -> List[Track]:
        """Get tracks that are currently active (recently updated)."""
        return [
            track for track in self.tracks.values()
            if track.time_since_update == 0 and track.hits >= self.min_hits
        ]

    def get_confirmed_tracks(self) -> List[Track]:
        """Get confirmed tracks (enough hits)."""
        return [
            track for track in self.tracks.values()
            if track.hits >= self.min_hits
        ]

    def remove_stale_tracks(self) -> None:
        """Remove tracks that haven't been updated for too long."""
        stale_ids = [
            tid for tid, track in self.tracks.items()
            if track.time_since_update > self.max_age
        ]
        for tid in stale_ids:
            del self.tracks[tid]


def create_ultralytics_tracker(tracker_type: str = "bytetrack.yaml") -> Any:
    """
    Create Ultralytics tracker instance.

    Args:
        tracker_type: Tracker configuration file (bytetrack.yaml or botsort.yaml)

    Returns:
        Tracker instance
    """
    # Ultralytics handles tracker internally during model.track()
    # This function is a placeholder for future custom tracker integration
    logger.info(f"Using Ultralytics built-in tracker: {tracker_type}")
    return tracker_type


def run_tracking_inference(
    model,
    frame: np.ndarray,
    tracker_config: str = "bytetrack.yaml",
    persist: bool = True,
    **kwargs
) -> Any:
    """
    Run tracking inference using Ultralytics model.track().

    Args:
        model: Ultralytics YOLO model
        frame: Input frame
        tracker_config: Tracker configuration file
        persist: Whether to persist tracks between frames
        **kwargs: Additional arguments for model.track()

    Returns:
        Tracking results
    """
    return model.track(
        frame,
        tracker=tracker_config,
        persist=persist,
        **kwargs
    )


def parse_tracking_results(results, frame_index: int, class_names: Dict[int, str]) -> List[Dict[str, Any]]:
    """
    Parse Ultralytics tracking results into structured format.

    Args:
        results: Ultralytics tracking results
        frame_index: Current frame index
        class_names: Class ID to name mapping

    Returns:
        List of tracked detections with track IDs
    """
    tracked_detections = []

    for result in results:
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            track_ids = result.boxes.id.cpu().numpy().astype(int)

            for box, conf, cls_id, track_id in zip(boxes, confidences, class_ids, track_ids):
                tracked_detections.append({
                    "track_id": int(track_id),
                    "class_id": int(cls_id),
                    "class_name": class_names.get(cls_id, f"class_{cls_id}"),
                    "confidence": float(conf),
                    "bbox_xyxy": box.tolist(),
                    "frame_index": frame_index
                })

    return tracked_detections

def parse_raw_detections(results, frame_index: int, class_names: Dict[int, str], target_class_ids: List[int] = None) -> List[Dict[str, Any]]:
    """
    Parse Ultralytics tracking results for raw detections (without track IDs).
    Useful for classes that don't track well (e.g., Number_Plate with low confidence).

    Args:
        results: Ultralytics tracking results
        frame_index: Current frame index
        class_names: Class ID to name mapping
        target_class_ids: List of class IDs to extract (default: all)

    Returns:
        List of raw detections (no track IDs)
    """
    raw_detections = []

    for result in results:
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            # Get track IDs if available (None for untracked)
            track_ids = None
            if result.boxes.id is not None:
                track_ids = result.boxes.id.cpu().numpy().astype(int)

            for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                cls_id = int(cls_id)
                if target_class_ids is not None and cls_id not in target_class_ids:
                    continue

                detection = {
                    "track_id": None,  # No track ID for raw detections
                    "class_id": cls_id,
                    "class_name": class_names.get(cls_id, f"class_{cls_id}"),
                    "confidence": float(conf),
                    "bbox_xyxy": box.tolist(),
                    "frame_index": frame_index
                }

                # Add track_id if this detection was tracked
                if track_ids is not None and i < len(track_ids):
                    detection["track_id"] = int(track_ids[i])

                raw_detections.append(detection)

    return raw_detections
