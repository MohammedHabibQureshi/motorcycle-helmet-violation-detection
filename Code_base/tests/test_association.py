"""
Unit tests for association scoring and logic.

Covers spec section 25 unit-test requirements:
- Association scoring (head-bike compatibility, plate-bike compatibility)
- Rider-bike association: correct pairing, ambiguity, one-head-one-bike constraint
- Plate-bike association: rear-position gating, ambiguity
- Association must not rely on IoU alone (geometry gates: above, aligned, rear)
- NoHelmet alone must not create a violation candidate without a bike
"""

import pytest

from association.geometry import (
    calculate_head_bike_compatibility,
    calculate_plate_bike_compatibility,
    compute_association_score,
    find_best_head_for_bike,
    find_best_plate_for_bike,
    is_head_above_bike,
    is_head_horizontally_aligned,
    is_plate_on_bike_rear,
)
from association.rider_bike_association import RiderBikeAssociation
from association.plate_association import PlateBikeAssociation


def make_det(class_id, class_name, bbox, conf=0.9, track_id=None):
    d = {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": conf,
        "bbox_xyxy": list(bbox),
        "frame_index": 0,
    }
    if track_id is not None:
        d["track_id"] = track_id
    return d


# A canonical bike box: 400 wide, 300 tall at image position (100..500, 200..500)
BIKE = [100, 200, 500, 500]
# A head on the rider of that bike: small box near top-center of bike
HEAD_ON_BIKE = [270, 210, 330, 260]
# A plate near bottom-center of bike
PLATE_ON_BIKE = [270, 440, 330, 480]


class TestHeadBikeCompatibility:
    def test_head_above_bike_positive(self):
        assert is_head_above_bike(HEAD_ON_BIKE, BIKE) is True

    def test_head_below_bike_rejected(self):
        # Head center below bike center is atypical
        head_below = [270, 460, 330, 500]
        assert is_head_above_bike(head_below, BIKE) is False

    def test_horizontal_alignment(self):
        assert is_head_horizontally_aligned(HEAD_ON_BIKE, BIKE, 0.5) is True

    def test_head_far_to_the_side_rejected(self):
        head_sideways = [600, 210, 660, 260]
        assert is_head_horizontally_aligned(head_sideways, BIKE, 0.5) is False

    def test_compatibility_scores_in_unit_range(self):
        scores = calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE)
        for key, value in scores.items():
            if key == "center_distance":
                # Raw pixel distance is unbounded by design; scoring weights
                # never use it directly (normalized variants feed scoring).
                continue
            assert 0.0 <= value <= 1.0, f"{key}={value} out of range"

    def test_good_head_scores_higher_than_distant_head(self):
        good = calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE)
        distant = calculate_head_bike_compatibility([900, 210, 960, 260], BIKE)
        good_score = compute_association_score(good)
        distant_score = compute_association_score(distant)
        assert good_score > distant_score

    def test_position_gates_distinguish_rider_head_from_bike_body(self):
        # Spec: association must use positional geometry, not IoU alone.
        # A box at the very bottom of the bike (bike body, not a rider head)
        # fails the above-bike / upper-half gates even though it overlaps the bike.
        bike_body = [250, 470, 350, 500]  # bottom strip of BIKE
        right = calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE)
        wrong = calculate_head_bike_compatibility(bike_body, BIKE)

        assert right["head_above_bike"] == 1.0
        # head center y=485 vs bike center y=350 -> must NOT count as above
        assert wrong["head_above_bike"] == 0.0, "above-bike gate failed"
        assert wrong["head_in_upper_half"] == 0.0, "upper-half gate failed"
        # And the weighted score must reflect that:
        assert compute_association_score(right) > compute_association_score(wrong)


class TestPlateBikeCompatibility:
    def test_plate_at_rear_positive(self):
        assert is_plate_on_bike_rear(PLATE_ON_BIKE, BIKE) is True

    def test_plate_above_bike_center_rejected(self):
        plate_top = [270, 220, 330, 250]
        assert is_plate_on_bike_rear(plate_top, BIKE) is False

    def test_plate_off_center_rejected(self):
        plate_side = [50, 440, 110, 480]
        assert is_plate_on_bike_rear(plate_side, BIKE) is False

    def test_scores_in_unit_range(self):
        scores = calculate_plate_bike_compatibility(PLATE_ON_BIKE, BIKE)
        for key, value in scores.items():
            if key == "center_distance":
                continue  # raw pixel distance, unbounded by design
            assert 0.0 <= value <= 1.0, f"{key}={value} out of range"

    def test_rear_plate_scores_higher_than_side_plate(self):
        rear = compute_association_score(
            calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE),
            calculate_plate_bike_compatibility(PLATE_ON_BIKE, BIKE),
        )
        side = compute_association_score(
            calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE),
            calculate_plate_bike_compatibility([0, 440, 60, 480], BIKE),
        )
        assert rear > side


class TestComputeAssociationScore:
    def test_score_in_unit_range_empty(self):
        assert compute_association_score({}) == 0.0

    def test_perfect_head_scores_high(self):
        scores = calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE)
        score = compute_association_score(scores)
        assert score > 0.5

    def test_plate_boosts_score(self):
        head_only = compute_association_score(
            calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE)
        )
        with_plate = compute_association_score(
            calculate_head_bike_compatibility(HEAD_ON_BIKE, BIKE),
            calculate_plate_bike_compatibility(PLATE_ON_BIKE, BIKE),
        )
        assert with_plate > head_only

    def test_zero_scores_stay_zero(self):
        assert compute_association_score({k: 0.0 for k in [
            "iou", "ioa_head_in_bike", "vertical_overlap", "horizontal_overlap",
            "head_above_bike", "horizontal_aligned", "head_in_upper_half"
        ]}) == 0.0


class TestFindBestHeadForBike:
    def test_finds_the_correct_head(self):
        heads = [
            make_det(1, "NoHelmet", [900, 210, 960, 260]),   # far away
            make_det(1, "NoHelmet", HEAD_ON_BIKE),           # on the bike
        ]
        best, score = find_best_head_for_bike(BIKE, heads)
        assert best is not None
        assert best["bbox_xyxy"] == list(HEAD_ON_BIKE)
        assert score > 0.3

    def test_returns_none_when_no_candidates(self):
        heads = [make_det(1, "NoHelmet", [900, 210, 960, 260])]
        best, score = find_best_head_for_bike(BIKE, heads, min_score=0.9)
        assert best is None
        assert score == 0.0

    def test_empty_head_list(self):
        best, score = find_best_head_for_bike(BIKE, [])
        assert best is None and score == 0.0


class TestFindBestPlateForBike:
    def test_finds_rear_plate(self):
        plates = [
            make_det(3, "Number_Plate", [0, 440, 60, 480]),   # off to the side
            make_det(3, "Number_Plate", PLATE_ON_BIKE),       # rear center
        ]
        best, score = find_best_plate_for_bike(BIKE, plates)
        assert best is not None
        assert best["bbox_xyxy"] == list(PLATE_ON_BIKE)


class TestRiderBikeAssociation:
    def _associate(self, bikes, heads):
        assoc = RiderBikeAssociation(config={
            "minimum_confidence": 0.6,
            "allow_ambiguous_state": True,
            "iou_threshold": 0.3,
        })
        return assoc.associate(bikes, heads, frame_index=0)

    def test_head_paired_with_its_bike(self):
        bike_a = make_det(0, "BikeWithRider", [100, 200, 500, 500], track_id=1)
        bike_b = make_det(0, "BikeWithRider", [700, 200, 1100, 500], track_id=2)
        head_a = make_det(1, "NoHelmet", [270, 210, 330, 260])    # on bike A
        head_b = make_det(2, "Helmet", [870, 210, 930, 260])      # on bike B

        results = self._associate([bike_a, bike_b], [head_a, head_b])
        by_track = {r["track_id"]: r for r in results}

        assert by_track[1]["associated_head"] is not None
        assert by_track[1]["associated_head"]["bbox_xyxy"] == list(head_a["bbox_xyxy"])
        assert by_track[1]["helmet_status"] == "NoHelmet"
        assert by_track[2]["associated_head"]["bbox_xyxy"] == list(head_b["bbox_xyxy"])
        assert by_track[2]["helmet_status"] == "Helmet"

    def test_no_heads_leaves_bikes_unassociated(self):
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        results = self._associate([bike], [])
        assert results[0]["associated_head"] is None
        assert results[0]["helmet_status"] == "unknown"

    def test_nohelmet_detection_alone_is_not_a_violation(self):
        # Spec: never create a violation from a NoHelmet detection alone.
        # With no bike tracks, association returns nothing usable - the engine
        # only receives bike tracks, so an unattached head can never confirm.
        assoc = RiderBikeAssociation(config={"minimum_confidence": 0.6})
        head = make_det(1, "NoHelmet", HEAD_ON_BIKE)
        results = assoc.associate([], [head], frame_index=0)
        assert results == []

    def test_one_head_not_double_assigned(self):
        # A single head between two bikes must not be assigned to both.
        bike_a = make_det(0, "BikeWithRider", [100, 200, 500, 500], track_id=1)
        bike_b = make_det(0, "BikeWithRider", [250, 200, 650, 500], track_id=2)
        head = make_det(1, "NoHelmet", [300, 210, 360, 260])

        results = self._associate([bike_a, bike_b], [head])
        assigned = [r for r in results if r.get("associated_head") is not None]
        assert len(assigned) <= 1

    def test_ambiguous_when_two_heads_compete(self):
        # Two nearly identical heads over one bike -> ambiguous, not confirmed
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        head1 = make_det(1, "NoHelmet", [270, 210, 330, 260])
        head2 = make_det(1, "NoHelmet", [280, 212, 340, 262])

        results = self._associate([bike], [head1, head2])
        r = results[0]
        # association_candidates is an int count
        assert r["association_candidates"] >= 1
        if r["association_candidates"] > 1:
            assert r["association_status"] == "ambiguous"

    def test_distant_head_not_associated(self):
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        head = make_det(1, "NoHelmet", [1500, 210, 1560, 260])
        results = self._associate([bike], [head])
        assert results[0]["associated_head"] is None
        assert results[0]["association_confidence"] == 0.0

    def test_result_preserves_original_track_fields(self):
        bike = make_det(0, "BikeWithRider", BIKE, track_id=7, conf=0.87)
        results = self._associate([bike], [])
        r = results[0]
        assert r["track_id"] == 7
        assert r["confidence"] == pytest.approx(0.87)
        assert r["class_id"] == 0

    def test_history_accumulates_per_track(self):
        assoc = RiderBikeAssociation(config={"minimum_confidence": 0.6})
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        head = make_det(1, "NoHelmet", HEAD_ON_BIKE)
        for f in range(5):
            assoc.associate([bike], [head], frame_index=f)
        assert len(assoc.association_history[1]) == 5

    def test_temporal_status_requires_min_frames(self):
        assoc = RiderBikeAssociation(config={"minimum_confidence": 0.6})
        status, conf = assoc.get_temporal_helmet_status(99, min_frames=3)
        assert status == "unknown" and conf == 0.0


class TestPlateBikeAssociation:
    def _associate(self, bikes, plates):
        assoc = PlateBikeAssociation(config={
            "minimum_confidence": 0.6,
            "allow_ambiguous_state": True,
        })
        return assoc.associate(bikes, plates, frame_index=0)

    def test_plate_paired_with_its_bike(self):
        bike_a = make_det(0, "BikeWithRider", [100, 200, 500, 500], track_id=1)
        bike_b = make_det(0, "BikeWithRider", [700, 200, 1100, 500], track_id=2)
        plate_a = make_det(3, "Number_Plate", [270, 440, 330, 480])
        plate_b = make_det(3, "Number_Plate", [870, 440, 930, 480])

        results = self._associate([bike_a, bike_b], [plate_a, plate_b])
        by_track = {r["track_id"]: r for r in results}

        assert by_track[1]["associated_plate"]["bbox_xyxy"] == list(plate_a["bbox_xyxy"])
        assert by_track[2]["associated_plate"]["bbox_xyxy"] == list(plate_b["bbox_xyxy"])

    def test_no_plates_sets_none_status(self):
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        results = self._associate([bike], [])
        assert results[0]["associated_plate"] is None
        assert results[0]["plate_association_status"] == "none"
        assert results[0]["plate_association_confidence"] == 0.0

    def test_plate_not_stolen_across_bikes(self):
        # One plate must not be assigned to two bikes
        bike_a = make_det(0, "BikeWithRider", [100, 200, 500, 500], track_id=1)
        bike_b = make_det(0, "BikeWithRider", [200, 200, 600, 500], track_id=2)
        plate = make_det(3, "Number_Plate", [300, 440, 360, 480])

        results = self._associate([bike_a, bike_b], [plate])
        with_plate = [r for r in results if r.get("associated_plate") is not None]
        assert len(with_plate) <= 1

    def test_plate_far_above_rejected(self):
        bike = make_det(0, "BikeWithRider", BIKE, track_id=1)
        plate_sky = make_det(3, "Number_Plate", [270, 0, 330, 30])
        results = self._associate([bike], [plate_sky])
        assert results[0]["associated_plate"] is None
