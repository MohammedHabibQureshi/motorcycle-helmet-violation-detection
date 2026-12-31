"""
Unit tests for tracking result parsing and track bookkeeping
(tracking/tracker.py).

Covers spec section 25 unit-test requirements for tracking:
- Parsing Ultralytics tracking results into the structured dict format
  the association layer consumes (track_id, class_name, bbox_xyxy, ...)
- Behavior when boxes or track ids are absent
- Track lifecycle: update, mark_missed, history, center
- TrackManager filtering (active/confirmed) and stale-track removal
"""

import numpy as np
import pytest

from tracking.tracker import (
    Track,
    TrackManager,
    parse_tracking_results,
    run_tracking_inference,
    create_ultralytics_tracker,
)

CLASS_NAMES = {0: "BikeWithRider", 1: "NoHelmet", 2: "Helmet", 3: "Number_Plate"}


class _FakeTensor:
    """Minimal stand-in for a torch tensor: .cpu().numpy() chain."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls, track_ids):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)
        self.id = None if track_ids is None else _FakeTensor(track_ids)


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


def make_result(n=1, with_ids=True, boxes=None):
    """Build a fake Ultralytics results list with n detections.

    xyxy uses float values to mirror Ultralytics float32 tensor output.
    """
    if boxes is None:
        boxes = _FakeBoxes(
            xyxy=[[100.0 + 10.0 * i, 200.0, 300.0 + 10.0 * i, 500.0] for i in range(n)],
            conf=[0.9 - 0.01 * i for i in range(n)],
            cls=[0] * n,
            track_ids=[i + 1 for i in range(n)] if with_ids else None,
        )
    return [_FakeResult(boxes)]


class TestParseTrackingResults:
    def test_parses_single_detection(self):
        out = parse_tracking_results(make_result(1), frame_index=7,
                                     class_names=CLASS_NAMES)
        assert len(out) == 1
        det = out[0]
        assert det["track_id"] == 1
        assert det["class_id"] == 0
        assert det["class_name"] == "BikeWithRider"
        assert det["confidence"] == pytest.approx(0.9)
        assert det["bbox_xyxy"] == [100.0, 200.0, 300.0, 500.0]
        assert det["frame_index"] == 7
        assert isinstance(det["track_id"], int)

    def test_parses_multiple_detections(self):
        boxes = _FakeBoxes(
            xyxy=[[0, 0, 10, 10], [20, 20, 40, 40]],
            conf=[0.8, 0.7],
            cls=[1, 3],
            track_ids=[5, 9],
        )
        out = parse_tracking_results(make_result(boxes=boxes), 0, CLASS_NAMES)
        assert len(out) == 2
        assert {(d["track_id"], d["class_name"]) for d in out} == {
            (5, "NoHelmet"), (9, "Number_Plate")
        }

    def test_no_boxes_returns_empty(self):
        out = parse_tracking_results([_FakeResult(None)], 0, CLASS_NAMES)
        assert out == []

    def test_no_track_ids_returns_empty(self):
        # Tracker not initialized yet: boxes exist but .id is None
        boxes = _FakeBoxes(
            xyxy=[[0, 0, 10, 10]], conf=[0.9], cls=[0], track_ids=None
        )
        out = parse_tracking_results(make_result(boxes=boxes), 0, CLASS_NAMES)
        assert out == []

    def test_empty_results_list(self):
        assert parse_tracking_results([], 0, CLASS_NAMES) == []

    def test_unknown_class_id_falls_back(self):
        boxes = _FakeBoxes(
            xyxy=[[0, 0, 10, 10]], conf=[0.9], cls=[99], track_ids=[1]
        )
        out = parse_tracking_results(make_result(boxes=boxes), 0, CLASS_NAMES)
        assert out[0]["class_name"] == "class_99"

    def test_bbox_values_are_floats(self):
        out = parse_tracking_results(make_result(1), 0, CLASS_NAMES)
        assert all(isinstance(v, float) for v in out[0]["bbox_xyxy"])


class TestTrack:
    def test_initial_state(self):
        t = Track(track_id=3, class_id=0, bbox_xyxy=[0, 0, 10, 10],
                  confidence=0.9, frame_index=0)
        assert t.track_id == 3
        assert t.age == 1
        assert t.hits == 1
        assert t.time_since_update == 0
        assert len(t.history) == 1

    def test_update_appends_history(self):
        t = Track(1, 0, [0, 0, 10, 10], 0.9, 0)
        t.update([2, 2, 12, 12], 0.8, 1)
        t.update([4, 4, 14, 14], 0.7, 2)
        assert t.hits == 3
        assert t.age == 3
        assert t.time_since_update == 0
        assert len(t.history) == 3
        assert t.history[-1]["frame_index"] == 2
        assert t.bbox_xyxy == [4, 4, 14, 14]

    def test_mark_missed(self):
        t = Track(1, 0, [0, 0, 10, 10], 0.9, 0)
        t.mark_missed()
        t.mark_missed()
        assert t.time_since_update == 2
        assert t.age == 3
        assert t.hits == 1  # misses do not count as hits
        assert len(t.history) == 1  # no history entry for a miss

    def test_get_center(self):
        t = Track(1, 0, [100, 200, 300, 500], 0.9, 0)
        assert t.get_center() == (200.0, 350.0)

    def test_to_dict_fields(self):
        t = Track(7, 2, [0, 0, 10, 10], 0.55, 4)
        d = t.to_dict()
        assert d["track_id"] == 7
        assert d["class_id"] == 2
        assert d["confidence"] == pytest.approx(0.55)
        assert d["frame_index"] == 4
        assert d["bbox_xyxy"] == [0, 0, 10, 10]
        assert "age" in d and "hits" in d and "time_since_update" in d


class TestTrackManager:
    def _manager_with_tracks(self):
        mgr = TrackManager(class_id=0, max_age=3, min_hits=3)
        # Track A: confirmed and fresh (3 hits)
        a = Track(1, 0, [0, 0, 10, 10], 0.9, 0)
        a.update([0, 0, 10, 10], 0.9, 1)
        a.update([0, 0, 10, 10], 0.9, 2)
        # Track B: confirmed but stale (3 hits, then 4 misses)
        b = Track(2, 0, [20, 20, 30, 30], 0.8, 0)
        b.update([20, 20, 30, 30], 0.8, 1)
        b.update([20, 20, 30, 30], 0.8, 2)
        for _ in range(4):
            b.mark_missed()
        # Track C: fresh but below min_hits
        c = Track(3, 0, [40, 40, 50, 50], 0.7, 0)
        mgr.tracks = {1: a, 2: b, 3: c}
        mgr.next_id = 4
        return mgr

    def test_active_tracks_require_fresh_and_min_hits(self):
        mgr = self._manager_with_tracks()
        active = mgr.get_active_tracks()
        assert [t.track_id for t in active] == [1]

    def test_confirmed_tracks_ignore_freshness(self):
        mgr = self._manager_with_tracks()
        confirmed = mgr.get_confirmed_tracks()
        assert {t.track_id for t in confirmed} == {1, 2}

    def test_remove_stale_tracks(self):
        mgr = self._manager_with_tracks()
        mgr.remove_stale_tracks()
        assert set(mgr.tracks.keys()) == {1, 3}  # stale track 2 removed

    def test_fresh_track_never_removed(self):
        mgr = self._manager_with_tracks()
        mgr.remove_stale_tracks()
        assert 1 in mgr.tracks  # time_since_update == 0 survives any max_age


class TestInferenceHelpers:
    def test_run_tracking_inference_delegates_to_model(self):
        calls = {}

        class FakeModel:
            def track(self, frame, **kwargs):
                calls.update(kwargs)
                calls["frame"] = frame
                return "results"

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        out = run_tracking_inference(
            FakeModel(), frame, tracker_config="bytetrack.yaml", persist=True
        )
        assert out == "results"
        assert calls["tracker"] == "bytetrack.yaml"
        assert calls["persist"] is True
        assert calls["frame"] is frame

    def test_create_ultralytics_tracker_returns_config(self):
        assert create_ultralytics_tracker("botsort.yaml") == "botsort.yaml"
        assert create_ultralytics_tracker() == "bytetrack.yaml"
