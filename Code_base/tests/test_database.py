"""
Unit tests for the database layer (storage/database.py).

Uses a temporary database root so tests never touch the real
runtime_data/violations.db.

Covers:
- Violation insert / update / query roundtrip
- Evidence referencing
- Statistics aggregation
- JSON export
"""

import json
import pytest

from storage.database import ViolationDatabase, create_database


@pytest.fixture
def db(tmp_path):
    config = {
        "root": str(tmp_path / "runtime_data"),
        "database_subdir": "database",
    }
    return ViolationDatabase(config)


def make_event(event_id="ev001", track_id=1, source_id="cam1", **overrides):
    event = {
        "event_id": event_id,
        "track_id": track_id,
        "source_id": source_id,
        "frame_index": 100,
        "timestamp": "2026-01-01T00:00:00",
        "helmet_status": "NoHelmet",
        "association_confidence": 0.92,
        "plate_association_status": "confirmed",
        "plate_text": None,
        "plate_confidence": None,
        "review_status": "pending",
        "evidence_dir": None,
        "model_checkpoint": "best.pt",
    }
    event.update(overrides)
    return event


class TestInsertAndQuery:
    def test_insert_and_get(self, db):
        assert db.insert_violation(make_event()) is True
        row = db.get_violation("ev001")
        assert row is not None
        assert row["track_id"] == 1
        assert row["helmet_status"] == "NoHelmet"
        assert row["association_confidence"] == pytest.approx(0.92)

    def test_get_missing_returns_none(self, db):
        assert db.get_violation("nonexistent") is None

    def test_update_fields(self, db):
        db.insert_violation(make_event())
        ok = db.update_violation("ev001", {
            "review_status": "approved",
            "plate_text": "MH12AB1234",
        })
        assert ok is True
        row = db.get_violation("ev001")
        assert row["review_status"] == "approved"
        assert row["plate_text"] == "MH12AB1234"

    def test_get_violations_filter_by_review_status(self, db):
        db.insert_violation(make_event("ev001"))
        db.insert_violation(make_event("ev002", review_status="approved"))
        db.insert_violation(make_event("ev003", review_status="approved"))
        approved = db.get_violations(review_status="approved")
        assert len(approved) == 2
        all_rows = db.get_violations()
        assert len(all_rows) == 3

    def test_get_violations_limit(self, db):
        for i in range(10):
            db.insert_violation(make_event(f"ev{i:03d}"))
        assert len(db.get_violations(limit=5)) == 5

    def test_empty_plate_text_is_none(self, db):
        db.insert_violation(make_event())
        row = db.get_violation("ev001")
        assert row["plate_text"] is None


class TestEvidence:
    def test_add_and_get_evidence(self, db):
        db.insert_violation(make_event())
        db.add_evidence("ev001", "head_crop", "D:/evidence/h1.jpg")
        db.add_evidence("ev001", "plate_crop", "D:/evidence/p1.jpg")
        evidence = db.get_evidence("ev001")
        assert len(evidence) == 2
        types = {e["evidence_type"] for e in evidence}
        assert types == {"head_crop", "plate_crop"}

    def test_evidence_for_missing_event(self, db):
        assert db.get_evidence("nonexistent") == []


class TestStatistics:
    def test_statistics_aggregation(self, db):
        db.insert_violation(make_event("ev001", source_id="cam1"))
        db.insert_violation(make_event("ev002", source_id="cam1", review_status="approved"))
        db.insert_violation(make_event("ev003", source_id="cam2"))
        db.add_evidence("ev001", "full_frame", "D:/f1.jpg")

        stats = db.get_statistics()
        assert stats["total_violations"] == 3
        assert stats["by_source"]["cam1"] == 2
        assert stats["by_source"]["cam2"] == 1
        assert stats["by_review_status"]["pending"] == 2
        assert stats["by_review_status"]["approved"] == 1
        assert stats["total_evidence_files"] == 1

    def test_statistics_empty_db(self, db):
        stats = db.get_statistics()
        assert stats["total_violations"] == 0
        assert stats["total_evidence_files"] == 0


class TestExport:
    def test_export_to_json(self, db, tmp_path):
        db.insert_violation(make_event())
        db.add_evidence("ev001", "bike_crop", "D:/b1.jpg")
        out = tmp_path / "export.json"
        assert db.export_to_json(out) is True
        data = json.loads(out.read_text(encoding="utf-8"))
        assert len(data["violations"]) == 1
        assert len(data["evidence"]) == 1
        assert "exported_at" in data
