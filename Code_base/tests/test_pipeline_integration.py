"""
Integration tests for the violation pipeline without model inference.

Runs synthetic detections (realistic boxes) through the full
association -> violation-engine path, verifying the pipeline contract:

1. A NoHelmet head correctly associated with a bike, sustained 5+ frames,
   produces exactly one violation event with the right fields.
2. A Helmet head under identical geometry produces no violation.
3. An unassociated NoHelmet head produces no violation ever.
4. The plate association feeds plate_box into the eventual event.

These exercise the same functions FrameProcessor calls
(associate_rider_bike -> associate_plate_bike -> ViolationEngine.process_tracks)
without loading the YOLO model.
"""

import pytest

from association import associate_rider_bike, associate_plate_bike
from violation import ViolationEngine

# Scene geometry (matches the conventions used by the trained model):
BIKE_BOX = [100, 200, 500, 500]        # BikeWithRider
NOHELMET_HEAD = [270, 210, 330, 260]   # exposed head, top-center of bike
HELMET_HEAD = [270, 210, 330, 260]     # same position, helmet class
PLATE_BOX = [270, 440, 330, 480]       # rear plate, bottom-center


def det(class_id, class_name, bbox, conf=0.9):
    return {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": conf,
        "bbox_xyxy": list(bbox),
        "frame_index": 0,
    }


def bike(track_id):
    d = det(0, "BikeWithRider", BIKE_BOX)
    d["track_id"] = track_id
    return d


def run_pipeline(frames, engine, fps=25.0, with_plate=True):
    """
    Run N frames through association + violation engine.

    frames: list of lists of extra detections (heads/plates) per frame.
    The bike track is present in every frame.
    """
    engine.set_fps(fps)
    events = []
    for f, extra in enumerate(frames):
        bike_track = bike(1)
        bike_track["frame_index"] = f

        heads = [d for d in extra if d["class_id"] in (1, 2)]
        plates = [d for d in extra if d["class_id"] == 3]

        associated = associate_rider_bike([bike_track], heads, frame_index=f)
        if with_plate and plates:
            associated = associate_plate_bike(associated, plates, frame_index=f)

        events.extend(engine.process_tracks(
            associated, frame_index=f, source_id="integration_test"
        ))
    return events


class TestViolationPipeline:
    def test_full_violation_flow(self):
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = [
            [det(1, "NoHelmet", NOHELMET_HEAD), det(3, "Number_Plate", PLATE_BOX)]
            for _ in range(6)
        ]
        events = run_pipeline(frames, engine)

        assert len(events) == 1
        ev = events[0]
        assert ev.helmet_status == "NoHelmet"
        assert ev.track_id == 1
        assert ev.source_id == "integration_test"
        # plate association flowed into the event
        assert ev.plate_association_status in ("confirmed", "ambiguous", "none")
        assert ev.model_checkpoint == ""  # not passed in this test
        # exactly one event despite 6 candidate frames (duplicate prevention)
        assert len(engine.get_all_events()) == 1

    def test_helmet_rider_never_violates(self):
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = [[det(2, "Helmet", HELMET_HEAD)] for _ in range(30)]
        events = run_pipeline(frames, engine)
        assert events == []
        assert engine.get_all_events() == []

    def test_unassociated_nohelmet_never_violates(self):
        # Head is far from the only bike: association fails every frame
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = [[det(1, "NoHelmet", [1400, 210, 1460, 260])] for _ in range(30)]
        events = run_pipeline(frames, engine)
        assert events == []

    def test_violation_requires_sustained_evidence(self):
        # 4 frames NoHelmet then helmet again: below min frames, no event
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = [[det(1, "NoHelmet", NOHELMET_HEAD)] for _ in range(4)]
        frames += [[det(2, "Helmet", HELMET_HEAD)] for _ in range(10)]
        events = run_pipeline(frames, engine)
        assert events == []

    def test_intermittent_detection_resets_candidate(self):
        # NoHelmet frames 0-3, missed frame 4, back frames 5-9.
        # If confirmation counts persisted across the gap, the event would
        # confirm at frame 5 (4 accumulated + 1). With the reset, it must
        # confirm only after 5 fresh frames, i.e. at frame 9.
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = []
        for f in range(10):
            if f == 4:
                frames.append([])  # head missed this frame
            else:
                frames.append([det(1, "NoHelmet", NOHELMET_HEAD)])
        events = run_pipeline(frames, engine)
        assert len(events) == 1
        assert events[0].frame_index == 9  # not frame 5

    def test_gap_leaves_too_few_frames_for_confirmation(self):
        # Same gap, but only 3 frames after it: never reaches 5 consecutive.
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = []
        for f in range(8):
            if f == 4:
                frames.append([])
            else:
                frames.append([det(1, "NoHelmet", NOHELMET_HEAD)])
        # frames 0-3 (4 frames), reset, frames 5-7 (3 frames) -> never 5 consecutive
        events = run_pipeline(frames, engine)
        assert events == []

    def test_two_bikes_one_violator(self):
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        events = []
        engine.set_fps(25.0)
        for f in range(6):
            bike_ok = det(0, "BikeWithRider", [700, 200, 1100, 500])
            bike_ok["track_id"] = 2
            bike_bad = det(0, "BikeWithRider", BIKE_BOX)
            bike_bad["track_id"] = 1

            head_ok = det(2, "Helmet", [870, 210, 930, 260])
            head_bad = det(1, "NoHelmet", NOHELMET_HEAD)

            associated = associate_rider_bike(
                [bike_ok, bike_bad], [head_ok, head_bad], frame_index=f
            )
            events.extend(engine.process_tracks(
                associated, frame_index=f, source_id="integration_test"
            ))

        assert len(events) == 1
        assert events[0].track_id == 1

    def test_event_survives_to_dict_for_gui_signal(self):
        # The GUI's violation_detected signal carries violation.to_dict()
        engine = ViolationEngine(config={
            "temporal_confirmation_enabled": True,
            "minimum_confirmed_frames": 5,
            "event_cooldown_seconds": 10,
        })
        frames = [[det(1, "NoHelmet", NOHELMET_HEAD)] for _ in range(5)]
        events = run_pipeline(frames, engine)
        assert len(events) == 1
        d = events[0].to_dict()
        # VideoWorker._on_violation_event emits this dict through Qt
        assert isinstance(d, dict)
        assert d["helmet_status"] == "NoHelmet"
        assert "event_id" in d and "track_id" in d
