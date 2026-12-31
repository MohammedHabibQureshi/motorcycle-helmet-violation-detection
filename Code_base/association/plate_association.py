"""
Number Plate Association Module for Helmet Violation Detection System.
Associates Number_Plate detections with BikeWithRider tracks.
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
    calculate_plate_bike_compatibility,
    compute_association_score,
    find_best_plate_for_bike,
    is_plate_on_bike_rear
)

logger = logging.getLogger(__name__)


class PlateBikeAssociation:
    """
    Associates Number_Plate detections with BikeWithRider tracks.
    Uses geometric compatibility, track history, and temporal consistency.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_association_config()
        self.min_confidence = self.config.get("minimum_confidence", 0.60)
        self.allow_ambiguous = self.config.get("allow_ambiguous_state", True)

        # Track association history
        self.association_history: Dict[int, List[Dict]] = defaultdict(list)
        self.max_history = 30  # Larger window for post-process re-association (plates are rare detections)

    def associate(
        self,
        bike_tracks: List[Dict[str, Any]],
        plate_detections: List[Dict[str, Any]],
        frame_index: int
    ) -> List[Dict[str, Any]]:
        """
        Associate plate detections with bike tracks.

        Args:
            bike_tracks: List of BikeWithRider tracked detections with track_id
            plate_detections: List of Number_Plate detections
            frame_index: Current frame index

        Returns:
            List of bike tracks with associated plate information
        """
        if not bike_tracks or not plate_detections:
            # Return bikes with no plate association
            for bike in bike_tracks:
                bike["associated_plate"] = None
                bike["plate_association_confidence"] = 0.0
                bike["plate_association_status"] = "none"
            return bike_tracks

        # Track which plates have been assigned
        assigned_plates = set()
        results = []

        for bike in bike_tracks:
            bike_box = bike["bbox_xyxy"]
            bike_track_id = bike.get("track_id")

            # Find compatible plates for this bike
            compatible_plates = []

            for plate in plate_detections:
                plate_id = id(plate)
                if plate_id in assigned_plates:
                    continue

                plate_box = plate["bbox_xyxy"]

                # Quick geometric filtering
                if not is_plate_on_bike_rear(plate_box, bike_box):
                    continue

                # Calculate compatibility scores
                scores = calculate_plate_bike_compatibility(plate_box, bike_box)

                # Compute plate-only score directly (not combined with head)
                plate_weights = {
                    "iou": 0.15,
                    "ioa_plate_in_bike": 0.20,
                    "vertical_overlap": 0.10,
                    "horizontal_overlap": 0.10,
                    "plate_at_rear": 0.25,
                    "plate_in_lower_half": 0.20,
                }
                score = sum(
                    scores.get(k, 0) * plate_weights.get(k, 0)
                    for k in plate_weights
                )

                if score >= self.min_confidence * 0.8:  # Slightly lower threshold for plates
                    compatible_plates.append({
                        "plate": plate,
                        "score": score,
                        "scores": scores
                    })

            # Sort by score
            compatible_plates.sort(key=lambda x: x["score"], reverse=True)

            # Assign best plate if available
            associated_plate = None
            association_confidence = 0.0
            association_status = "none"

            if compatible_plates:
                best = compatible_plates[0]
                associated_plate = best["plate"]
                association_confidence = best["score"]

                # Check for ambiguity
                if len(compatible_plates) > 1 and compatible_plates[1]["score"] > association_confidence * 0.8:
                    association_status = "ambiguous"
                else:
                    association_status = "confirmed"
                    assigned_plates.add(id(associated_plate))

            # Build result
            result = bike.copy()
            result["associated_plate"] = associated_plate
            result["plate_association_confidence"] = association_confidence
            result["plate_association_status"] = association_status
            result["plate_association_candidates"] = len(compatible_plates)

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
        """Update plate association history."""
        history_entry = {
            "frame_index": frame_index,
            "has_plate": association_result["associated_plate"] is not None,
            "association_confidence": association_result["plate_association_confidence"],
            "association_status": association_result["plate_association_status"],
            "associated_plate": association_result["associated_plate"]
        }

        self.association_history[track_id].append(history_entry)

        if len(self.association_history[track_id]) > self.max_history:
            self.association_history[track_id] = self.association_history[track_id][-self.max_history:]

    def get_temporal_plate_association(self, track_id: int, min_frames: int = 1) -> Tuple[Optional[Dict], float, str]:
        """
        Get temporally consistent plate association for a track.

        Searches the track's full association history for any plate detection
        that was associated with this bike. Since plate detections are rare
        (often <2% of frames), even a single confirmed association within the
        history window is strong evidence.

        Args:
            track_id: Bike track ID
            min_frames: Minimum history entries required

        Returns:
            (plate_detection, confidence, status)
        """
        history = self.association_history.get(track_id, [])

        if len(history) < min_frames:
            return None, 0.0, "insufficient_evidence"

        # Search entire history (most recent first) for any plate association
        confirmed_entries = [h for h in history if h["association_status"] == "confirmed" and h.get("associated_plate")]
        ambiguous_entries = [h for h in history if h["association_status"] == "ambiguous" and h.get("associated_plate")]

        if confirmed_entries:
            # Use the most recent confirmed plate
            plate = confirmed_entries[-1]["associated_plate"]
            avg_conf = sum(h["association_confidence"] for h in confirmed_entries) / len(confirmed_entries)
            return plate, avg_conf, "confirmed"

        if ambiguous_entries:
            # Use the most recent ambiguous plate
            plate = ambiguous_entries[-1]["associated_plate"]
            avg_conf = sum(h["association_confidence"] for h in ambiguous_entries) / len(ambiguous_entries)
            return plate, avg_conf, "ambiguous"

        return None, 0.0, "no_plate"

    def clear_history(self, track_id: Optional[int] = None) -> None:
        """Clear association history."""
        if track_id is not None:
            self.association_history.pop(track_id, None)
        else:
            self.association_history.clear()


def associate_plate_bike(
    bike_tracks: List[Dict[str, Any]],
    plate_detections: List[Dict[str, Any]],
    frame_index: int,
    config: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Convenience function for plate-bike association.

    Args:
        bike_tracks: BikeWithRider tracks with track_id
        plate_detections: Number_Plate detections
        frame_index: Current frame index
        config: Optional association config

    Returns:
        Bike tracks with associated plate info
    """
    associator = PlateBikeAssociation(config)
    return associator.associate(bike_tracks, plate_detections, frame_index)