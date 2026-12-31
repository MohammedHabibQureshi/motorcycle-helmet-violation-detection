"""
Evidence Capture Module for Helmet Violation Detection System.
Captures and saves violation evidence: crops, full frames, and video clips.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import uuid

from settings import get_evidence_config, get_video_config

logger = logging.getLogger(__name__)


class EvidenceCapture:
    """
    Captures and manages violation evidence.
    Saves head crops, bike crops, plate crops, full frames, and video clips.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_evidence_config()
        self.root_dir = Path(self.config.get("root", "D:/projects/Helmet-detection/runtime_data/evidence"))

        # Create subdirectories
        self.head_crops_dir = self.root_dir / "head_crops"
        self.bike_crops_dir = self.root_dir / "bike_crops"
        self.plate_crops_dir = self.root_dir / "plate_crops"
        self.full_frames_dir = self.root_dir / "full_frames"
        self.clips_dir = self.root_dir / "clips"

        for dir_path in [
            self.head_crops_dir,
            self.bike_crops_dir,
            self.plate_crops_dir,
            self.full_frames_dir,
            self.clips_dir
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Settings
        self.save_head_crop = self.config.get("save_head_crop", True)
        self.save_bike_crop = self.config.get("save_bike_crop", True)
        self.save_plate_crop = self.config.get("save_plate_crop", True)
        self.save_full_frame = self.config.get("save_full_frame", True)
        self.save_clip = self.config.get("save_clip", True)

        self.clip_pre_frames = self.config.get("clip_pre_frames", 30)
        self.clip_post_frames = self.config.get("clip_post_frames", 30)
        self.clip_fps = self.config.get("clip_fps", 25)

        # Crop padding
        self.crop_padding = self.config.get("crop_padding", 10)

        logger.info(f"EvidenceCapture initialized with root: {self.root_dir}")

    def capture_violation_evidence(
        self,
        event: Dict[str, Any],
        frame: np.ndarray,
        frame_index: int,
        tracked_detections: List[Dict[str, Any]],
        fps: float = 25.0,
        clip_buffer: Optional[List[np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        Capture all evidence for a confirmed violation event.

        Args:
            event: Violation event dictionary
            frame: Current frame (where violation was confirmed)
            frame_index: Current frame index
            tracked_detections: All tracked detections in current frame
            fps: Video FPS
            clip_buffer: Optional circular buffer of recent frames for clip

        Returns:
            Dictionary with paths to saved evidence
        """
        event_id = event.get("event_id", str(uuid.uuid4())[:8])
        track_id = event.get("track_id")
        timestamp = event.get("timestamp", datetime.now().isoformat().replace(":", "-"))

        # Sanitize timestamp for filesystem
        safe_timestamp = timestamp.replace(":", "-").replace(".", "-")

        evidence_paths = {
            "event_id": event_id,
            "track_id": track_id,
            "timestamp": timestamp,
            "head_crop": None,
            "bike_crop": None,
            "plate_crop": None,
            "full_frame": None,
            "clip": None
        }

        # Find the relevant bike track
        bike_track = None
        for det in tracked_detections:
            if det.get("track_id") == track_id and det.get("class_id") == 0:  # BikeWithRider
                bike_track = det
                break

        if not bike_track:
            logger.warning(f"No bike track found for track_id {track_id}")
            return evidence_paths

        bike_box = bike_track["bbox_xyxy"]
        associated_head = bike_track.get("associated_head")

        # Get associated plate from violation event first (post-process re-association),
        # fall back to bike track
        associated_plate = event.get("associated_plate") or bike_track.get("associated_plate")

        # Create event-specific subdirectories
        event_dir = self.root_dir / f"event_{event_id}_{safe_timestamp}"
        event_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save head crop (NoHelmet detection)
        if self.save_head_crop and associated_head:
            head_path = self._save_crop(
                frame, associated_head["bbox_xyxy"],
                event_dir / f"head_{event_id}.jpg",
                "head"
            )
            evidence_paths["head_crop"] = str(head_path)

        # 2. Save bike crop (BikeWithRider detection)
        if self.save_bike_crop:
            bike_path = self._save_crop(
                frame, bike_box,
                event_dir / f"bike_{event_id}.jpg",
                "bike"
            )
            evidence_paths["bike_crop"] = str(bike_path)

        # 3. Save plate crop (Number_Plate detection)
        if self.save_plate_crop and associated_plate:
            plate_path = self._save_crop(
                frame, associated_plate["bbox_xyxy"],
                event_dir / f"plate_{event_id}.jpg",
                "plate"
            )
            evidence_paths["plate_crop"] = str(plate_path)

        # 4. Save full annotated frame
        if self.save_full_frame:
            frame_path = self._save_full_frame(
                frame, event_dir / f"frame_{event_id}.jpg"
            )
            evidence_paths["full_frame"] = str(frame_path)

        # 5. Save video clip from buffer
        if self.save_clip and clip_buffer:
            clip_path = self._save_clip(
                clip_buffer, event_dir / f"clip_{event_id}.mp4", fps
            )
            evidence_paths["clip"] = str(clip_path)

        # 6. Save metadata
        metadata_path = self._save_metadata(event, evidence_paths, event_dir / f"metadata_{event_id}.json")
        evidence_paths["metadata"] = str(metadata_path)

        logger.info(f"Evidence captured for event {event_id}: {evidence_paths}")
        return evidence_paths

    def _save_crop(
        self,
        frame: np.ndarray,
        bbox: List[float],
        output_path: Path,
        crop_type: str
    ) -> Path:
        """Save a cropped region from the frame."""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]

        # Add padding
        pad = self.crop_padding
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        # Ensure valid crop
        if x2 <= x1 or y2 <= y1:
            logger.warning(f"Invalid {crop_type} crop coordinates: {bbox}")
            # Create empty placeholder
            placeholder = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.imwrite(str(output_path), placeholder)
            return output_path

        crop = frame[y1:y2, x1:x2].copy()
        cv2.imwrite(str(output_path), crop)
        return output_path

    def _save_full_frame(self, frame: np.ndarray, output_path: Path) -> Path:
        """Save full frame."""
        cv2.imwrite(str(output_path), frame)
        return output_path

    def _save_clip(
        self,
        clip_buffer: List[np.ndarray],
        output_path: Path,
        fps: float
    ) -> Path:
        """Save video clip from frame buffer."""
        if not clip_buffer:
            logger.warning("Empty clip buffer, skipping clip save")
            return output_path

        # Get frame dimensions from first frame
        h, w = clip_buffer[0].shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

        for frame in clip_buffer:
            writer.write(frame)

        writer.release()
        logger.info(f"Clip saved: {output_path} ({len(clip_buffer)} frames)")
        return output_path

    def _save_metadata(
        self,
        event: Dict[str, Any],
        evidence_paths: Dict[str, Any],
        output_path: Path
    ) -> Path:
        """Save event metadata as JSON."""
        import json

        metadata = {
            "event": event,
            "evidence_paths": evidence_paths,
            "capture_time": datetime.now().isoformat(),
            "model_checkpoint": event.get("model_checkpoint", ""),
            "source_id": event.get("source_id", ""),
            "frame_index": event.get("frame_index", 0)
        }

        with open(output_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        return output_path

    def get_event_evidence_dir(self, event_id: str, timestamp: str) -> Path:
        """Get the evidence directory for an event."""
        safe_timestamp = timestamp.replace(":", "-").replace(".", "-")
        return self.root_dir / f"event_{event_id}_{safe_timestamp}"


def create_evidence_capture(config: Optional[Dict[str, Any]] = None) -> EvidenceCapture:
    """Factory function to create evidence capture."""
    return EvidenceCapture(config)