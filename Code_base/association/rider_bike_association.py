"""
Rider-Bike Association Module for Helmet Violation Detection System.
Associates NoHelmet/Helmet detections with BikeWithRider tracks.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

from settings import get_association_config
from .geometry import (
    calculate_head_bike_compatibility,
    compute_association_score,
    find_best_head_for_bike,
    is_head_above_bike,
    is_head_horizontally_aligned
)

logger = logging.getLogger(__name__)


class RiderBikeAssociation:
    """
    Associates rider head detections (NoHelmet/Helmet) with BikeWithRider tracks.
    Uses geometric compatibility, track history, and temporal consistency.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_association_config()
        self.min_confidence = self.config.get("minimum_confidence", 0.60)
        self.allow_ambiguous = self.config.get("allow_ambiguous_state", True)
        self.iou_threshold = self.config.get("iou_threshold", 0.3)

        # Track association history for temporal consistency
        self.association_history: Dict[int, List[Dict]] = defaultdict(list)
        self.max_history = 10

    def associate(
        self,
        bike_tracks: List[Dict[str, Any]],
        head_detections: List[Dict[str, Any]],
        frame_index: int
    ) -> List[Dict[str, Any]]:
        """
        Associate head detections with bike tracks.

        Args:
            bike_tracks: List of BikeWithRider tracked detections with track_id
            head_detections: List of NoHelmet/Helmet detections
            frame_index: Current frame index

        Returns:
            List of bike tracks with associated head information
        """
        # Filter head detections by class
        no_helmet_detections = [h for h in head_detections if h["class_id"] == 1]
        helmet_detections = [h for h in head_detections if h["class_id"] == 2]
        all_heads = no_helmet_detections + helmet_detections

        if not bike_tracks or not all_heads:
            # Keep the result contract consistent with the heads-present path
            # (mirrors PlateBikeAssociation: every bike always carries the keys).
            for bike in bike_tracks:
                bike["associated_head"] = None
                bike["helmet_status"] = "unknown"
                bike["association_confidence"] = 0.0
                bike["association_status"] = "none"
                bike["association_candidates"] = 0
            return bike_tracks

        # Track which heads have been assigned
        assigned_heads = set()
        results = []

        for bike in bike_tracks:
            bike_box = bike["bbox_xyxy"]
            bike_track_id = bike.get("track_id")

            # Find compatible heads for this bike
            compatible_heads = []

            for head in all_heads:
                head_id = id(head)  # Use object id for tracking assignment
                if head_id in assigned_heads:
                    continue

                head_box = head["bbox_xyxy"]

                # Quick geometric filtering
                if not is_head_above_bike(head_box, bike_box):
                    continue
                if not is_head_horizontally_aligned(head_box, bike_box):
                    continue

                # Calculate compatibility scores
                scores = calculate_head_bike_compatibility(head_box, bike_box)
                score = compute_association_score(scores)

                if score >= self.min_confidence:
                    compatible_heads.append({
                        "head": head,
                        "score": score,
                        "scores": scores
                    })

            # Sort by score
            compatible_heads.sort(key=lambda x: x["score"], reverse=True)

            # Associate ALL compatible heads (not just the best one)
            # This enables multi-rider detection (2-setter, 3-setter, 4-setter)
            associated_heads = []
            association_confidences = []
            association_status = "none"
            helmet_statuses = []

            if compatible_heads:
                # Assign ALL heads that meet the confidence threshold
                for head_match in compatible_heads:
                    associated_heads.append(head_match["head"])
                    association_confidences.append(head_match["score"])
                    helmet_statuses.append(head_match["head"]["class_name"])
                    assigned_heads.add(id(head_match["head"]))

                # Determine overall association status
                if len(compatible_heads) > 1 and compatible_heads[1]["score"] > compatible_heads[0]["score"] * 0.8:
                    association_status = "ambiguous"  # Multiple competing heads
                else:
                    association_status = "confirmed"

            # Best head (for backward compatibility with existing code)
            best_head = associated_heads[0] if associated_heads else None
            best_confidence = association_confidences[0] if association_confidences else 0.0
            primary_helmet_status = helmet_statuses[0] if helmet_statuses else "unknown"

            # Build result with MULTI-RIDER support
            result = bike.copy()
            result["associated_head"] = best_head  # Backward compatible
            result["associated_heads"] = associated_heads  # NEW: all heads
            result["helmet_status"] = primary_helmet_status  # Backward compatible
            result["helmet_statuses"] = helmet_statuses  # NEW: all statuses
            result["association_confidence"] = best_confidence
            result["association_confidences"] = association_confidences  # NEW: all confidences
            result["association_status"] = association_status
            result["association_candidates"] = len(compatible_heads)
            result["rider_count"] = len(associated_heads)  # NEW: number of riders

            # Update history
            if bike_track_id is not None:
                self._update_history(bike_track_id, result, frame_index)

            results.append(result)

        return results

    def _update_history(
        self,
        track_id: int,
        association_result: Dict[str, Any],
        frame_index: int
    ) -> None:
        """Update association history for temporal consistency."""
        history_entry = {
            "frame_index": frame_index,
            "helmet_status": association_result["helmet_status"],
            "helmet_statuses": association_result.get("helmet_statuses", []),
            "rider_count": association_result.get("rider_count", 0),
            "association_confidence": association_result["association_confidence"],
            "association_confidences": association_result.get("association_confidences", []),
            "association_status": association_result["association_status"]
        }

        self.association_history[track_id].append(history_entry)

        # Trim history
        if len(self.association_history[track_id]) > self.max_history:
            self.association_history[track_id] = self.association_history[track_id][-self.max_history:]

    def get_temporal_helmet_status(self, track_id: int, min_frames: int = 3) -> Tuple[str, float]:
        """
        Get temporally consistent helmet status for a track (primary rider).

        Args:
            track_id: Bike track ID
            min_frames: Minimum frames for confirmation

        Returns:
            (status, confidence) where status is "NoHelmet", "Helmet", or "unknown"
        """
        history = self.association_history.get(track_id, [])

        if len(history) < min_frames:
            return "unknown", 0.0

        # Count statuses in recent history
        recent = history[-min_frames:]
        no_helmet_count = sum(1 for h in recent if h["helmet_status"] == "NoHelmet")
        helmet_count = sum(1 for h in recent if h["helmet_status"] == "Helmet")
        unknown_count = sum(1 for h in recent if h["helmet_status"] == "unknown")

        # Require consistent status
        if no_helmet_count >= min_frames * 0.7:
            avg_conf = sum(h["association_confidence"] for h in recent if h["helmet_status"] == "NoHelmet") / max(1, no_helmet_count)
            return "NoHelmet", avg_conf
        elif helmet_count >= min_frames * 0.7:
            avg_conf = sum(h["association_confidence"] for h in recent if h["helmet_status"] == "Helmet") / max(1, helmet_count)
            return "Helmet", avg_conf

        return "unknown", 0.0

    def get_temporal_multi_rider_status(self, track_id: int, min_frames: int = 3) -> Dict[str, Any]:
        """
        Get temporally consistent multi-rider status for a track.

        Args:
            track_id: Bike track ID
            min_frames: Minimum frames for confirmation

        Returns:
            Dict with rider_count, per-rider helmet statuses, and overall violation flag
        """
        history = self.association_history.get(track_id, [])

        if len(history) < min_frames:
            return {
                "rider_count": 0,
                "helmet_statuses": [],
                "no_helmet_count": 0,
                "helmet_count": 0,
                "violation": False,
                "confidence": 0.0
            }

        # Use most recent frame with max riders
        recent = history[-min_frames:]
        max_rider_frame = max(recent, key=lambda h: h.get("rider_count", 0))
        rider_count = max_rider_frame.get("rider_count", 0)
        helmet_statuses = max_rider_frame.get("helmet_statuses", [])
        association_confidences = max_rider_frame.get("association_confidences", [])

        # Count helmet statuses
        no_helmet_count = sum(1 for s in helmet_statuses if s == "NoHelmet")
        helmet_count = sum(1 for s in helmet_statuses if s == "Helmet")

        # Violation if ANY rider has NoHelmet
        violation = no_helmet_count > 0
        avg_conf = sum(association_confidences) / max(1, len(association_confidences)) if association_confidences else 0.0

        return {
            "rider_count": rider_count,
            "helmet_statuses": helmet_statuses,
            "no_helmet_count": no_helmet_count,
            "helmet_count": helmet_count,
            "violation": violation,
            "confidence": avg_conf
        }

    def clear_history(self, track_id: Optional[int] = None) -> None:
        """Clear association history."""
        if track_id is not None:
            self.association_history.pop(track_id, None)
        else:
            self.association_history.clear()


def associate_rider_bike(
    bike_tracks: List[Dict[str, Any]],
    head_detections: List[Dict[str, Any]],
    frame_index: int,
    config: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Convenience function for rider-bike association.

    Args:
        bike_tracks: BikeWithRider tracks with track_id
        head_detections: NoHelmet/Helmet detections
        frame_index: Current frame index
        config: Optional association config

    Returns:
        Bike tracks with associated head info
    """
    associator = RiderBikeAssociation(config)
    return associator.associate(bike_tracks, head_detections, frame_index)