"""
Violation Detection Engine for Helmet Violation Detection System.
Confirms violations through temporal consistency and manages violation events.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from settings import get_violation_config


logger = logging.getLogger(__name__)


@dataclass
class ViolationEvent:
    """Represents a confirmed helmet violation event."""
    event_id: str
    track_id: int
    source_id: str
    frame_index: int
    timestamp: str
    helmet_status: str  # "NoHelmet"
    association_confidence: float
    plate_association_status: str  # "confirmed", "ambiguous", "none"
    plate_text: Optional[str] = None
    plate_confidence: Optional[float] = None
    plate_box: Optional[List[float]] = None
    associated_plate: Optional[Dict[str, Any]] = None
    review_status: str = "pending"
    evidence_dir: Optional[str] = None
    model_checkpoint: str = ""
    # Multi-rider fields (2-setter / 3-setter / 4-setter detection)
    rider_count: int = 1
    no_helmet_count: int = 1
    helmet_statuses: Optional[List[str]] = None
    head_boxes: Optional[List[List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "source_id": self.source_id,
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "helmet_status": self.helmet_status,
            "association_confidence": self.association_confidence,
            "plate_association_status": self.plate_association_status,
            "plate_text": self.plate_text,
            "plate_confidence": self.plate_confidence,
            "plate_box": self.plate_box,
            "associated_plate": self.associated_plate,
            "review_status": self.review_status,
            "evidence_dir": self.evidence_dir,
            "model_checkpoint": self.model_checkpoint,
            "rider_count": self.rider_count,
            "no_helmet_count": self.no_helmet_count,
            "helmet_statuses": self.helmet_statuses,
            "head_boxes": self.head_boxes
        }


class ViolationEngine:
    """
    Manages violation detection with temporal confirmation.
    Tracks potential violations and confirms them after sustained evidence.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_violation_config()
        self.temporal_enabled = self.config.get("temporal_confirmation_enabled", True)
        self.min_confirmed_frames = self.config.get("minimum_confirmed_frames", 5)
        self.cooldown_seconds = self.config.get("event_cooldown_seconds", 10)
        self.max_track_age = self.config.get("max_track_age", 30)

        # Track violation candidates
        self.violation_candidates: Dict[int, Dict[str, Any]] = {}
        self.confirmed_events: List[ViolationEvent] = []
        self.track_cooldowns: Dict[int, float] = {}  # track_id -> last event time

        # Frame timing for cooldown
        self.fps = 25.0
        self.frame_count = 0

    def set_fps(self, fps: float) -> None:
        """Set FPS for timing calculations."""
        self.fps = fps

    def process_tracks(
        self,
        associated_tracks: List[Dict[str, Any]],
        frame_index: int,
        source_id: str,
        model_checkpoint: str = ""
    ) -> List[ViolationEvent]:
        """
        Process associated tracks and generate violation events.

        Args:
            associated_tracks: Bike tracks with helmet/plate association info
            frame_index: Current frame index
            source_id: Source identifier
            model_checkpoint: Model checkpoint path used

        Returns:
            List of newly confirmed violation events
        """
        self.frame_count = frame_index
        new_events = []

        # Update existing candidates
        active_track_ids = set()

        for track in associated_tracks:
            track_id = track.get("track_id")
            if track_id is None:
                continue

            active_track_ids.add(track_id)

            # Get temporal helmet status
            helmet_status = track.get("helmet_status", "unknown")
            helmet_statuses = track.get("helmet_statuses", [])
            association_conf = track.get("association_confidence", 0.0)
            association_confidences = track.get("association_confidences", [])
            association_status = track.get("association_status", "none")
            plate_status = track.get("plate_association_status", "none")
            plate_conf = track.get("plate_association_confidence", 0.0)
            rider_count = track.get("rider_count", 0)
            no_helmet_count = sum(1 for s in helmet_statuses if s == "NoHelmet")

            # Check if this track is a violation candidate
            # Violation if ANY rider has NoHelmet (multi-rider support)
            has_no_helmet_rider = no_helmet_count > 0
            is_violation_candidate = (
                has_no_helmet_rider and
                association_status in ["confirmed", "ambiguous"] and
                association_conf >= 0.5
            )

            if is_violation_candidate:
                self._update_candidate(track, frame_index)
            else:
                # Not a violation candidate, remove if exists
                self.violation_candidates.pop(track_id, None)

        # Remove candidates for tracks that are no longer active
        stale_tracks = set(self.violation_candidates.keys()) - active_track_ids
        for track_id in stale_tracks:
            del self.violation_candidates[track_id]

        # Check for confirmed violations
        for track_id, candidate in list(self.violation_candidates.items()):
            if self._is_confirmed(candidate):
                # Cooldown only applies to repeat events: a track's FIRST
                # violation must never be gated by the cooldown period.
                is_first_event = track_id not in self.track_cooldowns
                if is_first_event or self._check_cooldown(track_id):
                    event = self._create_event(candidate, source_id, model_checkpoint)
                    new_events.append(event)
                    self.confirmed_events.append(event)
                    self.track_cooldowns[track_id] = frame_index / self.fps
                    logger.info(f"Violation confirmed: {event.event_id} for track {track_id}")

                    # Remove candidate after confirmation
                    del self.violation_candidates[track_id]

        return new_events

    def _update_candidate(self, track: Dict[str, Any], frame_index: int) -> None:
        """Update or create violation candidate."""
        track_id = track["track_id"]

        # Compute multi-rider info for this frame
        helmet_statuses = track.get("helmet_statuses", [])
        associated_heads = track.get("associated_heads", [])
        no_helmet_count = sum(1 for s in helmet_statuses if s == "NoHelmet")

        if track_id not in self.violation_candidates:
            self.violation_candidates[track_id] = {
                "track_id": track_id,
                "first_frame": frame_index,
                "last_frame": frame_index,
                "confirmation_count": 0,
                "max_association_conf": 0.0,
                "helmet_status": "NoHelmet",
                "rider_count": 0,
                "max_rider_count": 0,
                "no_helmet_count": 0,
                "max_no_helmet_count": 0,
                "helmet_statuses": [],
                "associated_heads": [],
                "head_boxes": [],
                "plate_status": track.get("plate_association_status", "none"),
                "plate_confidence": track.get("plate_association_confidence", 0.0),
                "associated_plate": track.get("associated_plate"),
                "bike_box": track["bbox_xyxy"],
                "head_box": track.get("associated_head", {}).get("bbox_xyxy") if track.get("associated_head") else None,
                "plate_box": track.get("associated_plate", {}).get("bbox_xyxy") if track.get("associated_plate") else None,
            }

        candidate = self.violation_candidates[track_id]
        candidate["last_frame"] = frame_index
        candidate["confirmation_count"] += 1
        candidate["max_association_conf"] = max(
            candidate["max_association_conf"],
            track.get("association_confidence", 0.0)
        )

        # Update multi-rider info (keep the frame with the MOST riders observed)
        rider_count = len(associated_heads)
        if rider_count >= candidate["max_rider_count"]:
            candidate["rider_count"] = rider_count
            candidate["max_rider_count"] = rider_count
            candidate["helmet_statuses"] = helmet_statuses
            candidate["associated_heads"] = associated_heads
            candidate["head_boxes"] = [
                h.get("bbox_xyxy") for h in associated_heads if h.get("bbox_xyxy")
            ]
        candidate["no_helmet_count"] = no_helmet_count
        candidate["max_no_helmet_count"] = max(
            candidate["max_no_helmet_count"], no_helmet_count
        )

        # Update plate info if available
        if track.get("associated_plate"):
            candidate["plate_status"] = track.get("plate_association_status", "none")
            candidate["plate_confidence"] = track.get("plate_association_confidence", 0.0)
            candidate["associated_plate"] = track.get("associated_plate")
            candidate["plate_box"] = track.get("associated_plate", {}).get("bbox_xyxy")

    def _is_confirmed(self, candidate: Dict[str, Any]) -> bool:
        """Check if candidate meets confirmation criteria."""
        if not self.temporal_enabled:
            return candidate["confirmation_count"] >= 1

        return candidate["confirmation_count"] >= self.min_confirmed_frames

    def _check_cooldown(self, track_id: int) -> bool:
        """Check if track is past cooldown period."""
        last_event_time = self.track_cooldowns.get(track_id, 0)
        current_time = self.frame_count / self.fps
        return (current_time - last_event_time) >= self.cooldown_seconds

    def _create_event(
        self,
        candidate: Dict[str, Any],
        source_id: str,
        model_checkpoint: str
    ) -> ViolationEvent:
        """Create violation event from confirmed candidate."""
        event_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().isoformat()

        # Include plate info from candidate for OCR
        plate_box = candidate.get("plate_box")
        associated_plate = candidate.get("associated_plate")

        # Multi-rider info (fall back to single-rider counts for legacy candidates)
        rider_count = candidate.get("rider_count", 1) or 1
        no_helmet_count = candidate.get("no_helmet_count", 1)
        helmet_statuses = candidate.get("helmet_statuses") or ["NoHelmet"]
        head_boxes = candidate.get("head_boxes") or []

        return ViolationEvent(
            event_id=event_id,
            track_id=candidate["track_id"],
            source_id=source_id,
            frame_index=candidate["last_frame"],
            timestamp=timestamp,
            helmet_status=candidate["helmet_status"],
            association_confidence=candidate["max_association_conf"],
            plate_association_status=candidate["plate_status"],
            plate_text=None,  # Will be filled by OCR
            plate_confidence=None,
            plate_box=plate_box,
            associated_plate=associated_plate,
            review_status="pending",
            evidence_dir=None,  # Will be filled by evidence capture
            model_checkpoint=model_checkpoint,
            rider_count=rider_count,
            no_helmet_count=no_helmet_count,
            helmet_statuses=helmet_statuses,
            head_boxes=head_boxes
        )

    def get_all_events(self) -> List[ViolationEvent]:
        """Get all confirmed events."""
        return self.confirmed_events

    def get_candidate_count(self) -> int:
        """Get number of active candidates."""
        return len(self.violation_candidates)

    def clear_candidates(self) -> None:
        """Clear all candidates."""
        self.violation_candidates.clear()


def create_violation_engine(config: Optional[Dict[str, Any]] = None) -> ViolationEngine:
    """Factory function to create violation engine."""
    return ViolationEngine(config)