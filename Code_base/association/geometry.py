"""
Geometry utilities for rider-bike and plate-bike association.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from .iou import (
    calculate_iou, calculate_ioa, get_box_center, get_box_area,
    calculate_center_distance, calculate_normalized_center_distance,
    calculate_vertical_overlap, calculate_horizontal_overlap,
    box_contains_point, box_contains_box
)


def is_head_above_bike(head_box: List[float], bike_box: List[float]) -> bool:
    """
    Check if head box is positioned above the bike box (typical rider position).

    Args:
        head_box: NoHelmet or Helmet box [x1, y1, x2, y2]
        bike_box: BikeWithRider box [x1, y1, x2, y2]

    Returns:
        True if head is above bike
    """
    head_center_y = get_box_center(head_box)[1]
    bike_center_y = get_box_center(bike_box)[1]

    # Head should be above bike center (smaller y value in image coordinates)
    return head_center_y < bike_center_y


def is_head_horizontally_aligned(head_box: List[float], bike_box: List[float], threshold: float = 0.5) -> bool:
    """
    Check if head is horizontally aligned with bike (center x within bike width * threshold).

    Args:
        head_box: Head detection box
        bike_box: BikeWithRider box
        threshold: Fraction of bike width for alignment tolerance

    Returns:
        True if horizontally aligned
    """
    head_center_x = get_box_center(head_box)[0]
    bike_x1, _, bike_x2, _ = bike_box
    bike_center_x = (bike_x1 + bike_x2) / 2
    bike_width = bike_x2 - bike_x1

    return abs(head_center_x - bike_center_x) < (bike_width * threshold)


def is_plate_on_bike_rear(plate_box: List[float], bike_box: List[float]) -> bool:
    """
    Check if plate is positioned at the rear of the bike (typical plate position).

    Args:
        plate_box: Number_Plate box [x1, y1, x2, y2]
        bike_box: BikeWithRider box [x1, y1, x2, y2]

    Returns:
        True if plate is at bike rear
    """
    plate_center = get_box_center(plate_box)
    bike_x1, bike_y1, bike_x2, bike_y2 = bike_box
    bike_center_x = (bike_x1 + bike_x2) / 2
    bike_center_y = (bike_y1 + bike_y2) / 2
    bike_bottom = bike_y2

    # Plate should be horizontally centered and near bottom of bike
    horizontal_aligned = abs(plate_center[0] - bike_center_x) < (bike_x2 - bike_x1) * 0.4
    vertical_position = plate_center[1] > bike_center_y  # Below bike center

    return horizontal_aligned and vertical_position


def calculate_head_bike_compatibility(head_box: List[float], bike_box: List[float]) -> Dict[str, float]:
    """
    Calculate compatibility scores between head detection and bike detection.

    Returns:
        Dictionary of compatibility metrics
    """
    scores = {}

    # IoU - how much head overlaps with bike
    scores["iou"] = calculate_iou(head_box, bike_box)

    # IoA - how much of head is inside bike
    scores["ioa_head_in_bike"] = calculate_ioa(head_box, bike_box)

    # IoA - how much of bike contains head
    scores["ioa_bike_contains_head"] = calculate_ioa(bike_box, head_box)

    # Center distance (normalized)
    scores["center_distance"] = calculate_center_distance(head_box, bike_box)

    # Vertical overlap - head should overlap vertically with upper portion of bike
    scores["vertical_overlap"] = calculate_vertical_overlap(head_box, bike_box)

    # Horizontal overlap - head should be horizontally within bike
    scores["horizontal_overlap"] = calculate_horizontal_overlap(head_box, bike_box)

    # Position checks
    scores["head_above_bike"] = 1.0 if is_head_above_bike(head_box, bike_box) else 0.0
    scores["horizontal_aligned"] = 1.0 if is_head_horizontally_aligned(head_box, bike_box) else 0.0

    # Head in upper portion of bike
    head_center_y = get_box_center(head_box)[1]
    bike_y1, bike_y2 = bike_box[1], bike_box[3]
    bike_height = bike_y2 - bike_y1
    upper_portion_threshold = bike_y1 + bike_height * 0.5
    scores["head_in_upper_half"] = 1.0 if head_center_y < upper_portion_threshold else 0.0

    return scores


def calculate_plate_bike_compatibility(plate_box: List[float], bike_box: List[float]) -> Dict[str, float]:
    """
    Calculate compatibility scores between plate detection and bike detection.

    Returns:
        Dictionary of compatibility metrics
    """
    scores = {}

    # IoU
    scores["iou"] = calculate_iou(plate_box, bike_box)

    # IoA - how much of plate is inside bike
    scores["ioa_plate_in_bike"] = calculate_ioa(plate_box, bike_box)

    # Center distance
    scores["center_distance"] = calculate_center_distance(plate_box, bike_box)

    # Vertical overlap
    scores["vertical_overlap"] = calculate_vertical_overlap(plate_box, bike_box)

    # Horizontal overlap
    scores["horizontal_overlap"] = calculate_horizontal_overlap(plate_box, bike_box)

    # Position checks
    scores["plate_at_rear"] = 1.0 if is_plate_on_bike_rear(plate_box, bike_box) else 0.0

    # Plate in lower portion of bike
    plate_center_y = get_box_center(plate_box)[1]
    bike_y1, bike_y2 = bike_box[1], bike_box[3]
    bike_height = bike_y2 - bike_y1
    lower_portion_threshold = bike_y1 + bike_height * 0.5
    scores["plate_in_lower_half"] = 1.0 if plate_center_y > lower_portion_threshold else 0.0

    return scores


def compute_association_score(
    head_scores: Dict[str, float],
    plate_scores: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Compute combined association score from compatibility metrics.

    Args:
        head_scores: Head-bike compatibility scores
        plate_scores: Optional plate-bike compatibility scores
        weights: Custom weights for each metric

    Returns:
        Combined association score (0-1)
    """
    default_weights = {
        "iou": 0.20,
        "ioa_head_in_bike": 0.15,
        "vertical_overlap": 0.15,
        "horizontal_overlap": 0.10,
        "head_above_bike": 0.15,
        "horizontal_aligned": 0.10,
        "head_in_upper_half": 0.15,
    }

    plate_weights = {
        "iou": 0.15,
        "ioa_plate_in_bike": 0.20,
        "vertical_overlap": 0.10,
        "horizontal_overlap": 0.10,
        "plate_at_rear": 0.25,
        "plate_in_lower_half": 0.20,
    }

    w = weights or default_weights

    # Head score
    head_score = sum(
        head_scores.get(k, 0) * w.get(k, 0)
        for k in w
    )

    # Plate score (if available)
    plate_score = 0.0
    if plate_scores:
        plate_score = sum(
            plate_scores.get(k, 0) * plate_weights.get(k, 0)
            for k in plate_weights
        )

    # Combine scores
    if plate_scores:
        # Weighted combination: head is primary, plate is supporting
        return 0.7 * head_score + 0.3 * plate_score

    return head_score


def find_best_head_for_bike(
    bike_box: List[float],
    head_detections: List[Dict[str, Any]],
    min_score: float = 0.3
) -> Tuple[Optional[Dict[str, Any]], float]:
    """
    Find the best head detection for a given bike.

    Args:
        bike_box: BikeWithRider bounding box
        head_detections: List of head detections (NoHelmet/Helmet)
        min_score: Minimum score threshold

    Returns:
        (best_head_detection, score) or (None, 0)
    """
    best_head = None
    best_score = 0.0

    for head in head_detections:
        scores = calculate_head_bike_compatibility(head["bbox_xyxy"], bike_box)
        score = compute_association_score(scores)

        if score > best_score and score >= min_score:
            best_score = score
            best_head = head

    return best_head, best_score


def find_best_plate_for_bike(
    bike_box: List[float],
    plate_detections: List[Dict[str, Any]],
    min_score: float = 0.2
) -> Tuple[Optional[Dict[str, Any]], float]:
    """
    Find the best plate detection for a given bike.

    Args:
        bike_box: BikeWithRider bounding box
        plate_detections: List of Number_Plate detections
        min_score: Minimum score threshold

    Returns:
        (best_plate_detection, score) or (None, 0)
    """
    best_plate = None
    best_score = 0.0

    plate_weights = {
        "iou": 0.15,
        "ioa_plate_in_bike": 0.20,
        "vertical_overlap": 0.10,
        "horizontal_overlap": 0.10,
        "plate_at_rear": 0.25,
        "plate_in_lower_half": 0.20,
    }

    for plate in plate_detections:
        scores = calculate_plate_bike_compatibility(plate["bbox_xyxy"], bike_box)
        # Compute plate-only score directly (not combined with head)
        score = sum(
            scores.get(k, 0) * plate_weights.get(k, 0)
            for k in plate_weights
        )

        if score > best_score and score >= min_score:
            best_score = score
            best_plate = plate

    return best_plate, best_score