"""
Association module for Helmet Violation Detection System.
"""

from .iou import (
    calculate_iou,
    calculate_iou_batch,
    calculate_ioa,
    get_box_center,
    get_box_area,
    calculate_center_distance,
    calculate_normalized_center_distance,
    calculate_vertical_overlap,
    calculate_horizontal_overlap,
    box_contains_point,
    box_contains_box,
    boxes_overlap,
    clip_box_to_image,
    expand_box
)
from .geometry import (
    is_head_above_bike,
    is_head_horizontally_aligned,
    is_plate_on_bike_rear,
    calculate_head_bike_compatibility,
    calculate_plate_bike_compatibility,
    compute_association_score,
    find_best_head_for_bike,
    find_best_plate_for_bike
)
from .rider_bike_association import (
    RiderBikeAssociation,
    associate_rider_bike
)
from .plate_association import (
    PlateBikeAssociation,
    associate_plate_bike
)

__all__ = [
    # IoU utilities
    "calculate_iou",
    "calculate_iou_batch",
    "calculate_ioa",
    "get_box_center",
    "get_box_area",
    "calculate_center_distance",
    "calculate_normalized_center_distance",
    "calculate_vertical_overlap",
    "calculate_horizontal_overlap",
    "box_contains_point",
    "box_contains_box",
    "boxes_overlap",
    "clip_box_to_image",
    "expand_box",
    # Geometry
    "is_head_above_bike",
    "is_head_horizontally_aligned",
    "is_plate_on_bike_rear",
    "calculate_head_bike_compatibility",
    "calculate_plate_bike_compatibility",
    "compute_association_score",
    "find_best_head_for_bike",
    "find_best_plate_for_bike",
    # Rider-Bike Association
    "RiderBikeAssociation",
    "associate_rider_bike",
    # Plate-Bike Association
    "PlateBikeAssociation",
    "associate_plate_bike",
]