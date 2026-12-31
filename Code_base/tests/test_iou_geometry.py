"""
Unit tests for IoU and geometric utilities (association/iou.py).

Covers spec section 25 unit-test requirements:
- IoU calculation (identical, disjoint, partial overlap, degenerate boxes)
- IoA containment ratios
- Center distance (raw and normalized)
- Vertical/horizontal overlap ratios
- Coordinate clipping to image boundaries
- Box containment checks
"""

import math

import pytest

from association.iou import (
    calculate_iou,
    calculate_ioa,
    is_point_in_box,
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
    expand_box,
)


class TestCalculateIoU:
    def test_identical_boxes(self):
        box = [10, 10, 50, 50]
        assert calculate_iou(box, box) == pytest.approx(1.0)

    def test_disjoint_boxes(self):
        a = [0, 0, 10, 10]
        b = [20, 20, 30, 30]
        assert calculate_iou(a, b) == 0.0

    def test_touching_edges_only(self):
        # Share an edge but no area
        a = [0, 0, 10, 10]
        b = [10, 0, 20, 10]
        assert calculate_iou(a, b) == 0.0

    def test_partial_overlap_known_value(self):
        # a: 10x10 at origin; b: 10x10 offset by 5 in x and y
        a = [0, 0, 10, 10]
        b = [5, 5, 15, 15]
        # intersection 5x5=25, union 100+100-25=175
        assert calculate_iou(a, b) == pytest.approx(25 / 175)

    def test_contained_box(self):
        # b fully inside a: intersection=area(b), union=area(a)
        a = [0, 0, 100, 100]
        b = [10, 10, 20, 20]
        assert calculate_iou(a, b) == pytest.approx(100 / 10000)

    def test_symmetry(self):
        a = [0, 0, 10, 20]
        b = [5, 10, 15, 25]
        assert calculate_iou(a, b) == pytest.approx(calculate_iou(b, a))

    def test_degenerate_zero_area_box(self):
        # A line (zero height) has no area
        a = [0, 0, 10, 10]
        b = [0, 5, 10, 5]
        assert calculate_iou(a, b) == 0.0

    def test_inverted_box_treated_as_zero_area(self):
        a = [0, 0, 10, 10]
        b = [8, 9, 2, 1]  # x2 < x1, y2 < y1
        assert calculate_iou(a, b) == 0.0

    def test_both_degenerate(self):
        assert calculate_iou([0, 0, 0, 0], [5, 5, 5, 5]) == 0.0


class TestCalculateIoA:
    def test_fully_contained(self):
        inner = [10, 10, 20, 20]
        outer = [0, 0, 100, 100]
        assert calculate_ioa(inner, outer) == pytest.approx(1.0)

    def test_half_contained(self):
        # inner straddles the left edge of outer: half its area inside
        inner = [-10, 0, 10, 10]
        outer = [0, 0, 100, 100]
        assert calculate_ioa(inner, outer) == pytest.approx(0.5)

    def test_disjoint(self):
        assert calculate_ioa([0, 0, 10, 10], [50, 50, 60, 60]) == 0.0

    def test_zero_area_query_box(self):
        assert calculate_ioa([5, 5, 5, 5], [0, 0, 10, 10]) == 0.0

    def test_asymmetric_direction_matters(self):
        # Small box inside big box: IoA(small, big)=1 but IoA(big, small)=0.01
        small = [10, 10, 20, 20]
        big = [0, 0, 100, 100]
        assert calculate_ioa(small, big) == pytest.approx(1.0)
        assert calculate_ioa(big, small) == pytest.approx(0.01)


class TestBoxCenterAndArea:
    def test_center(self):
        assert get_box_center([0, 0, 10, 20]) == (5.0, 10.0)

    def test_center_negative_coords(self):
        assert get_box_center([-10, -10, 10, 10]) == (0.0, 0.0)

    def test_area(self):
        assert get_box_area([0, 0, 10, 20]) == 200

    def test_area_inverted_is_zero(self):
        assert get_box_area([10, 10, 0, 0]) == 0


class TestCenterDistance:
    def test_same_center(self):
        assert calculate_center_distance([0, 0, 10, 10], [2, 2, 8, 8]) == pytest.approx(0.0)

    def test_horizontal_distance(self):
        # centers (5,5) and (15,5)
        assert calculate_center_distance([0, 0, 10, 10], [10, 0, 20, 10]) == pytest.approx(10.0)

    def test_diagonal_distance(self):
        # centers (5,5) and (8,9): sqrt(9+16)=5
        assert calculate_center_distance([0, 0, 10, 10], [3, 4, 13, 14]) == pytest.approx(5.0)

    def test_normalized_center_distance(self):
        a = [0, 0, 10, 10]
        b = [10, 0, 20, 10]
        # distance 10, diagonal of 100x100 image is sqrt(2)*100
        expected = 10.0 / math.sqrt(100**2 + 100**2)
        assert calculate_normalized_center_distance(a, b, 100, 100) == pytest.approx(expected)


class TestOverlapRatios:
    def test_vertical_overlap_full_containment(self):
        # a's y-range fully inside b's
        a = [0, 10, 10, 20]
        b = [0, 0, 10, 30]
        assert calculate_vertical_overlap(a, b) == pytest.approx(1.0)

    def test_vertical_overlap_half(self):
        a = [0, 0, 10, 10]
        b = [0, 5, 10, 15]
        assert calculate_vertical_overlap(a, b) == pytest.approx(0.5)

    def test_vertical_overlap_disjoint(self):
        assert calculate_vertical_overlap([0, 0, 10, 10], [0, 20, 10, 30]) == 0.0

    def test_vertical_overlap_zero_height(self):
        assert calculate_vertical_overlap([0, 5, 10, 5], [0, 0, 10, 10]) == 0.0

    def test_horizontal_overlap_full(self):
        assert calculate_horizontal_overlap([0, 0, 10, 10], [0, 0, 10, 20]) == pytest.approx(1.0)

    def test_horizontal_overlap_half(self):
        assert calculate_horizontal_overlap([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(0.5)

    def test_horizontal_overlap_disjoint(self):
        assert calculate_horizontal_overlap([0, 0, 10, 10], [20, 0, 30, 10]) == 0.0


class TestContainment:
    def test_point_in_box(self):
        assert is_point_in_box((5, 5), [0, 0, 10, 10])
        assert is_point_in_box((0, 0), [0, 0, 10, 10])  # boundary inclusive
        assert not is_point_in_box((11, 5), [0, 0, 10, 10])

    def test_box_contains_point_alias(self):
        assert box_contains_point([0, 0, 10, 10], (5, 5))

    def test_box_contains_box(self):
        assert box_contains_box([0, 0, 100, 100], [10, 10, 20, 20])
        assert not box_contains_box([0, 0, 100, 100], [10, 10, 120, 20])
        # Exact equality counts as containment
        assert box_contains_box([5, 5, 10, 10], [5, 5, 10, 10])

    def test_boxes_overlap(self):
        assert boxes_overlap([0, 0, 10, 10], [5, 5, 15, 15])
        assert not boxes_overlap([0, 0, 10, 10], [20, 20, 30, 30])


class TestClipBoxToImage:
    def test_no_clipping_needed(self):
        assert clip_box_to_image([10, 10, 50, 50], 100, 100) == [10, 10, 50, 50]

    def test_clips_negative_and_overflow(self):
        assert clip_box_to_image([-10, -5, 120, 150], 100, 100) == [0, 0, 99, 99]

    def test_fully_outside_returns_zero_box(self):
        assert clip_box_to_image([200, 200, 300, 300], 100, 100) == [0, 0, 0, 0]

    def test_degenerate_after_clip(self):
        # Box squeezed to a single point at image edge -> invalid -> zero box
        assert clip_box_to_image([99, 99, 99, 99], 100, 100) == [0, 0, 0, 0]

    def test_result_within_bounds(self):
        clipped = clip_box_to_image([-50, -50, 500, 500], 640, 480)
        x1, y1, x2, y2 = clipped
        assert 0 <= x1 < x2 <= 639
        assert 0 <= y1 < y2 <= 479


class TestExpandBox:
    def test_expand_scales_around_center(self):
        # 10x10 box scaled 2x becomes 20x20 around same center
        result = expand_box([5, 5, 15, 15], 2.0, 1000, 1000)
        assert get_box_center(result) == get_box_center([5, 5, 15, 15])
        assert get_box_area(result) == pytest.approx(get_box_area([5, 5, 15, 15]) * 4)

    def test_expand_clips_to_image(self):
        result = expand_box([0, 0, 10, 10], 10.0, 100, 100)
        x1, y1, x2, y2 = result
        assert x1 >= 0 and y1 >= 0
        assert x2 <= 99 and y2 <= 99

    def test_scale_below_one_shrinks(self):
        original = expand_box([10, 10, 20, 20], 0.5, 1000, 1000)
        assert get_box_area(original) == pytest.approx(get_box_area([10, 10, 20, 20]) * 0.25)


class TestBatchIoU:
    def test_batch_matches_scalar(self):
        import numpy as np
        from association.iou import calculate_iou_batch

        boxes_a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
        boxes_b = np.array([[5, 5, 15, 15], [0, 0, 10, 10]], dtype=float)

        matrix = calculate_iou_batch(boxes_a, boxes_b)
        assert matrix.shape == (2, 2)
        assert matrix[0, 0] == pytest.approx(calculate_iou([0, 0, 10, 10], [5, 5, 15, 15]))
        assert matrix[0, 1] == pytest.approx(1.0)  # identical boxes
        assert matrix[1, 0] == pytest.approx(0.0)  # disjoint
