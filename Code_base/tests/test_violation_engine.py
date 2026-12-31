"""
Unit tests for the violation engine (violation/violation_engine.py).

Covers spec section 25 unit-test requirements:
- Temporal voting / confirmation (min 5 frames)
- Duplicate-event prevention (cooldown)
- Violation requires bike association, not NoHelmet detection alone
- Candidate removal when track disappears
- Event fields populated correctly
"""

import pytest

from violation.violation_engine import ViolationEngine, create_violation_engine


def make_track(track_id, helmet_status="NoHelmet", assoc_status="confirmed",
               assoc_conf=0.9, plate_status="none", frame_index=0,
               helmet_statuses=None):
    # Default to single-rider for backward compatibility with existing tests
    if helmet_statuses is None:
        helmet_statuses = [helmet_status]

    # Create distinct head boxes for each rider (spread horizontally)
    base_x1, base_y1, base_x2, base_y2 = 270, 210, 330, 260
    associated_heads = []
    for i in range(len(helmet_statuses)):
        offset = (i - (len(helmet_statuses) - 1) / 2) * 40
        associated_heads.append({
            "bbox_xyxy": [base_x1 + offset, base_y1, base_x2 + offset, base_y2],
            "class_name": helmet_statuses[i]
        })

    return {
        "track_id": track_id,
        "class_id": 0,
        "class_name": "BikeWithRider",
        "bbox_xyxy": [100, 200, 500, 500],
        "confidence": 0.9,
        "helmet_status": helmet_status,  # Primary (backward compat)
        "helmet_statuses": helmet_statuses,  # NEW: multi-rider
        "association_confidence": assoc_conf,
        "association_status": assoc_status,
        "associated_head": associated_heads[0] if associated_heads else None,
        "associated_heads": associated_heads,
        "rider_count": len(helmet_statuses),
        "association_confidences": [assoc_conf] * len(helmet_statuses),
        "plate_association_status": plate_status,
        "plate_association_confidence": 0.8 if plate_status != "none" else 0.0,
        "associated_plate": {"bbox_xyxy": [270, 440, 330, 480]} if plate_status != "none" else None,
    }


@pytest.fixture
def engine():
    """Engine with default config: temporal on, 5 frames, 10s cooldown."""
    return ViolationEngine(config={
        "temporal_confirmation_enabled": True,
        "minimum_confirmed_frames": 5,
        "event_cooldown_seconds": 10,
        "max_track_age": 30,
    })


class TestTemporalConfirmation:
    def test_below_min_frames_no_event(self, engine):
        engine.set_fps(25.0)
        for f in range(4):  # 4 < 5 required
            events = engine.process_tracks(
                [make_track(1)], frame_index=f, source_id="test"
            )
            assert events == []
        assert engine.get_candidate_count() == 1

    def test_at_min_frames_event_created(self, engine):
        engine.set_fps(25.0)
        events = []
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1)], frame_index=f, source_id="test"
            )
        assert len(events) == 1
        assert events[0].track_id == 1
        assert events[0].helmet_status == "NoHelmet"

    def test_temporal_disabled_confirms_immediately(self):
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": False,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        engine.set_fps(25.0)
        events = engine.process_tracks([make_track(1)], frame_index=0, source_id="test")
        assert len(events) == 1

    def test_one_frame_gap_resets_not_required_counts_persist(self, engine):
        # Candidate keeps counting while continuously present; a frame where the
        # track vanishes removes the candidate (tested separately). Here verify
        # counter accumulates across calls, not per-call.
        engine.set_fps(25.0)
        for f in range(3):
            engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        # 3rd frame, count should be 3, still below 5
        assert engine.get_candidate_count() == 1
        events = engine.process_tracks([make_track(1)], frame_index=3, source_id="test")
        assert events == []


class TestAssociationRequirement:
    def test_nohelmet_without_bike_association_no_violation(self, engine):
        engine.set_fps(25.0)
        # helmet_status NoHelmet but association not confirmed -> never a candidate
        for f in range(20):
            track = make_track(1, assoc_status="none", assoc_conf=0.0)
            events = engine.process_tracks([track], frame_index=f, source_id="test")
            assert events == []
        assert engine.get_candidate_count() == 0

    def test_helmet_status_never_creates_candidate(self, engine):
        engine.set_fps(25.0)
        for f in range(20):
            events = engine.process_tracks(
                [make_track(1, helmet_status="Helmet")], frame_index=f, source_id="test"
            )
            assert events == []

    def test_low_association_confidence_rejected(self, engine):
        engine.set_fps(25.0)
        # assoc_conf < 0.5 gate
        for f in range(20):
            track = make_track(1, assoc_status="confirmed", assoc_conf=0.45)
            events = engine.process_tracks([track], frame_index=f, source_id="test")
            assert events == []

    def test_ambiguous_association_still_candidate(self, engine):
        # Engine accepts ambiguous association as candidate (config-dependent policy)
        engine.set_fps(25.0)
        events = []
        for f in range(5):
            track = make_track(1, assoc_status="ambiguous", assoc_conf=0.7)
            events = engine.process_tracks([track], frame_index=f, source_id="test")
        assert len(events) == 1


class TestDuplicateEventPrevention:
    def test_cooldown_blocks_immediate_repeat(self, engine):
        engine.set_fps(25.0)
        # Confirm first event at frame 4 (0.16s)
        for f in range(5):
            engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        # Continue same track well past min frames: within cooldown (10s = 250 frames @25fps)
        events2 = engine.process_tracks([make_track(1)], frame_index=100, source_id="test")
        assert events2 == []
        events3 = engine.process_tracks([make_track(1)], frame_index=200, source_id="test")
        assert events3 == []

    def test_new_event_after_cooldown(self, engine):
        engine.set_fps(25.0)
        for f in range(5):
            engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        # 10s cooldown = 250 frames @ 25fps; candidate was deleted on confirm,
        # so track must re-accumulate 5 frames after cooldown expires.
        # Frame 251: cooldown passed, candidate starts rebuilding
        for f in range(251, 256):
            events = engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        assert len(events) == 1
        # Distinct event ids
        all_events = engine.get_all_events()
        assert len(all_events) == 2
        assert all_events[0].event_id != all_events[1].event_id

    def test_track_disappearance_removes_candidate(self, engine):
        engine.set_fps(25.0)
        for f in range(3):
            engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        # Track disappears
        engine.process_tracks([], frame_index=4, source_id="test")
        assert engine.get_candidate_count() == 0
        # Track reappears: must accumulate 5 fresh frames
        events = []
        for f in range(5, 9):
            events = engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        assert events == []


class TestEventFields:
    def test_event_field_values(self, engine):
        engine.set_fps(25.0)
        for f in range(5):
            track = make_track(1, plate_status="confirmed")
            events = engine.process_tracks(
                [track], frame_index=f, source_id="cam_01", model_checkpoint="best.pt"
            )
        assert len(events) == 1
        ev = events[0]
        assert ev.source_id == "cam_01"
        assert ev.model_checkpoint == "best.pt"
        assert ev.helmet_status == "NoHelmet"
        assert ev.association_confidence == pytest.approx(0.9)
        assert ev.plate_association_status == "confirmed"
        assert ev.plate_box == [270, 440, 330, 480]
        assert ev.review_status == "pending"
        assert ev.plate_text is None  # filled later by OCR
        assert ev.event_id  # non-empty

    def test_to_dict_roundtrip(self, engine):
        engine.set_fps(25.0)
        for f in range(5):
            events = engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        d = events[0].to_dict()
        assert set(d.keys()) >= {
            "event_id", "track_id", "source_id", "frame_index", "timestamp",
            "helmet_status", "association_confidence", "plate_association_status",
            "review_status", "model_checkpoint",
        }
        assert d["track_id"] == 1

    def test_frame_index_is_last_seen_frame(self, engine):
        engine.set_fps(25.0)
        for f in range(5):
            events = engine.process_tracks([make_track(1)], frame_index=f, source_id="test")
        assert events[0].frame_index == 4


class TestMultipleTracks:
    def test_independent_tracks_confirm_independently(self, engine):
        engine.set_fps(25.0)
        # Track 1 present from frame 0, track 2 only from frame 3
        for f in range(5):
            tracks = [make_track(1)]
            if f >= 3:
                tracks.append(make_track(2))
            engine.process_tracks(tracks, frame_index=f, source_id="test")
        events = engine.get_all_events()
        assert {e.track_id for e in events} == {1}  # only track 1 reached 5 frames
        assert engine.get_candidate_count() == 1  # track 2 still pending

    def test_two_violating_tracks_both_confirm(self, engine):
        engine.set_fps(25.0)
        for f in range(5):
            engine.process_tracks(
                [make_track(1), make_track(2)], frame_index=f, source_id="test"
            )
        events = engine.get_all_events()
        assert {e.track_id for e in events} == {1, 2}


class TestMultiRider:
    """Tests for multi-rider (2-setter / 3-setter / 4-setter) detection."""

    def test_two_setter_one_nohelmet_creates_violation(self, engine):
        """2 riders, one without helmet -> violation with rider_count=2, no_helmet_count=1."""
        engine.set_fps(25.0)
        helmet_statuses = ["NoHelmet", "Helmet"]
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
        assert len(events) == 1
        assert events[0].rider_count == 2
        assert events[0].no_helmet_count == 1
        assert events[0].helmet_statuses == ["NoHelmet", "Helmet"]

    def test_three_setter_two_nohelmet_creates_violation(self, engine):
        """3 riders, two without helmets -> violation with rider_count=3, no_helmet_count=2."""
        engine.set_fps(25.0)
        helmet_statuses = ["NoHelmet", "Helmet", "NoHelmet"]
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
        assert len(events) == 1
        assert events[0].rider_count == 3
        assert events[0].no_helmet_count == 2
        assert events[0].helmet_statuses == ["NoHelmet", "Helmet", "NoHelmet"]

    def test_four_setter_all_nohelmet_creates_violation(self, engine):
        """4 riders, all without helmets -> violation with rider_count=4, no_helmet_count=4."""
        engine.set_fps(25.0)
        helmet_statuses = ["NoHelmet", "NoHelmet", "NoHelmet", "NoHelmet"]
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
        assert len(events) == 1
        assert events[0].rider_count == 4
        assert events[0].no_helmet_count == 4

    def test_all_helmets_no_violation(self, engine):
        """All riders have helmets -> no violation even with multi-rider."""
        engine.set_fps(25.0)
        helmet_statuses = ["Helmet", "Helmet", "Helmet"]
        for f in range(10):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
            assert events == []
        assert engine.get_candidate_count() == 0

    def test_multi_rider_head_boxes_populated(self, engine):
        """Event includes head_boxes for all riders."""
        engine.set_fps(25.0)
        helmet_statuses = ["NoHelmet", "Helmet"]
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
        assert len(events) == 1
        assert events[0].head_boxes is not None
        assert len(events[0].head_boxes) == 2

    def test_to_dict_includes_multi_rider_fields(self, engine):
        """ViolationEvent.to_dict() includes new multi-rider fields."""
        engine.set_fps(25.0)
        helmet_statuses = ["NoHelmet", "Helmet"]
        for f in range(5):
            events = engine.process_tracks(
                [make_track(1, helmet_statuses=helmet_statuses)], frame_index=f, source_id="test"
            )
        d = events[0].to_dict()
        assert "rider_count" in d
        assert "no_helmet_count" in d
        assert "helmet_statuses" in d
        assert "head_boxes" in d
        assert d["rider_count"] == 2
        assert d["no_helmet_count"] == 1


class TestFactory:
    def test_create_violation_engine_default(self):
        engine = create_violation_engine()
        assert isinstance(engine, ViolationEngine)
        assert engine.min_confirmed_frames >= 1
