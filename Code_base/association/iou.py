"""
IoU (Intersection over Union) and geometry utilities for Helmet Violation Detection System.
"""

import numpy as np
from typing import List, Tuple, Optional


def calculate_iou(box_a: List[float], box_b: List[float]) -> float:
    """
    Calculate IoU between two bounding boxes in XYXY format.

    Args:
        box_a: [x1, y1, x2, y2]
        box_b: [x1, y1, x2, y2]

    Returns:
        IoU value (0.0 to 1.0)
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Calculate intersection
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_w = max(0, ix2 - ix1)
    intersection_h = max(0, iy2 - iy1)
    intersection = intersection_w * intersection_h

    # Calculate union
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Calculate IoU between two sets of boxes (vectorized).

    Args:
        boxes_a: Nx4 array of [x1, y1, x2, y2]
        boxes_b: Mx4 array of [x1, y1, x2, y2]

    Returns:
        NxM IoU matrix
    """
    # Expand dimensions for broadcasting
    # boxes_a: (N, 1, 4), boxes_b: (1, M, 4)
    boxes_a = boxes_a[:, np.newaxis, :]
    boxes_b = boxes_b[np.newaxis, :, :]

    # Intersection coordinates
    ix1 = np.maximum(boxes_a[..., 0], boxes_b[..., 0])
    iy1 = np.maximum(boxes_a[..., 1], boxes_b[..., 1])
    ix2 = np.minimum(boxes_a[..., 2], boxes_b[..., 2])
    iy2 = np.minimum(boxes_a[..., 3], boxes_b[..., 3])

    # Intersection area
    intersection_w = np.maximum(0, ix2 - ix1)
    intersection_h = np.maximum(0, iy2 - iy1)
    intersection = intersection_w * intersection_h

    # Areas
    area_a = (boxes_a[..., 2] - boxes_a[..., 0]) * (boxes_a[..., 3] - boxes_a[..., 1])
    area_b = (boxes_b[..., 2] - boxes_b[..., 0]) * (boxes_b[..., 3] - boxes_b[..., 1])

    # Union
    union = area_a + area_b - intersection

    # IoU
    iou = np.where(union > 0, intersection / union, 0.0)

    return iou


def calculate_ioa(box_a: List[float], box_b: List[float]) -> float:
    """
    Calculate Intersection over Area (IoA) - intersection / area of box_a.
    Useful for checking if box_a is contained in box_b.

    Args:
        box_a: [x1, y1, x2, y2] (query box)
        box_b: [x1, y1, x2, y2] (reference box)

    Returns:
        IoA value (0.0 to 1.0)
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_w = max(0, ix2 - ix1)
    intersection_h = max(0, iy2 - iy1)
    intersection = intersection_w * intersection_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)

    if area_a <= 0:
        return 0.0

    return intersection / area_a


def is_point_in_box(point: Tuple[float, float], box: List[float]) -> bool:
    """Check if a point is inside a bounding box."""
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def get_box_center(box: List[float]) -> Tuple[float, float]:
    """Get center point of bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def get_box_area(box: List[float]) -> float:
    """Get area of bounding box."""
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def calculate_center_distance(box_a: List[float], box_b: List[float]) -> float:
    """Calculate Euclidean distance between box centers."""
    center_a = get_box_center(box_a)
    center_b = get_box_center(box_b)
    return np.sqrt((center_a[0] - center_b[0])**2 + (center_a[1] - center_b[1])**2)


def calculate_normalized_center_distance(
    box_a: List[float],
    box_b: List[float],
    image_width: float,
    image_height: float
) -> float:
    """Calculate normalized center distance (0 to ~1.4)."""
    dist = calculate_center_distance(box_a, box_b)
    diagonal = np.sqrt(image_width**2 + image_height**2)
    return dist / diagonal if diagonal > 0 else 0.0


def calculate_vertical_overlap(box_a: List[float], box_b: List[float]) -> float:
    """Calculate vertical overlap ratio."""
    ay1, ay2 = box_a[1], box_a[3]
    by1, by2 = box_b[1], box_b[3]

    overlap = max(0, min(ay2, by2) - max(ay1, by1))
    height_a = ay2 - ay1
    height_b = by2 - by1
    min_height = min(height_a, height_b)

    if min_height <= 0:
        return 0.0

    return overlap / min_height


def calculate_horizontal_overlap(box_a: List[float], box_b: List[float]) -> float:
    """Calculate horizontal overlap ratio."""
    ax1, ax2 = box_a[0], box_a[2]
    bx1, bx2 = box_b[0], box_b[2]

    overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
    width_a = ax2 - ax1
    width_b = bx2 - bx1
    min_width = min(width_a, width_b)

    if min_width <= 0:
        return 0.0

    return overlap / min_width


def box_contains_point(box: List[float], point: Tuple[float, float]) -> bool:
    """Check if box contains point."""
    return is_point_in_box(point, box)


def box_contains_box(box_outer: List[float], box_inner: List[float]) -> bool:
    """Check if outer box fully contains inner box."""
    ox1, oy1, ox2, oy2 = box_outer
    ix1, iy1, ix2, iy2 = box_inner
    return ox1 <= ix1 and oy1 <= iy1 and ox2 >= ix2 and oy2 >= iy2


def boxes_overlap(box_a: List[float], box_b: List[float]) -> bool:
    """Check if two boxes overlap at all."""
    return calculate_iou(box_a, box_b) > 0


def clip_box_to_image(box: List[float], image_width: int, image_height: int) -> List[float]:
    """Clip bounding box to image boundaries."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))

    # Ensure valid box
    if x2 <= x1 or y2 <= y1:
        return [0, 0, 0, 0]

    return [x1, y1, x2, y2]


def expand_box(box: List[float], scale: float, image_width: int, image_height: int) -> List[float]:
    """Expand box by scale factor around center."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = x2 - x1, y2 - y1

    new_w, new_h = w * scale, h * scale
    new_x1 = cx - new_w / 2
    new_y1 = cy - new_h / 2
    new_x2 = cx + new_w / 2
    new_y2 = cy + new_h / 2

    return clip_box_to_image([new_x1, new_y1, new_x2, new_y2], image_width, image_height)