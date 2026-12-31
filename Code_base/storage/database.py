"""
Database Module for Helmet Violation Detection System.
SQLite database for storing violations, evidence, and review status.
"""

import logging
import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
from contextlib import contextmanager

from settings import get_storage_config

logger = logging.getLogger(__name__)


class ViolationDatabase:
    """
    SQLite database for violation events, evidence, and review workflow.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_storage_config()
        self.root_dir = Path(self.config.get("root", "D:/projects/Helmet-detection/runtime_data"))
        self.db_dir = self.root_dir / self.config.get("database_subdir", "database")
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.db_dir / "violations.db"

        self._init_database()
        logger.info(f"Database initialized: {self.db_path}")

    def _init_database(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    track_id INTEGER NOT NULL,
                    source_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    helmet_status TEXT NOT NULL,
                    association_confidence REAL NOT NULL,
                    plate_association_status TEXT NOT NULL,
                    plate_text TEXT,
                    plate_confidence REAL,
                    review_status TEXT DEFAULT 'pending',
                    evidence_dir TEXT,
                    model_checkpoint TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    rider_count INTEGER DEFAULT 1,
                    no_helmet_count INTEGER DEFAULT 1,
                    helmet_statuses TEXT,
                    head_boxes TEXT
                );

                CREATE TABLE IF NOT EXISTS evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    evidence_type TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (event_id) REFERENCES violations (event_id)
                );

                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    source_id TEXT NOT NULL,
                    first_frame INTEGER NOT NULL,
                    last_frame INTEGER NOT NULL,
                    total_frames INTEGER NOT NULL,
                    helmet_status TEXT,
                    plate_association_status TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_violations_event_id ON violations(event_id);
                CREATE INDEX IF NOT EXISTS idx_violations_timestamp ON violations(timestamp);
                CREATE INDEX IF NOT EXISTS idx_violations_review_status ON violations(review_status);
                CREATE INDEX IF NOT EXISTS idx_evidence_event_id ON evidence(event_id);
                CREATE INDEX IF NOT EXISTS idx_tracks_track_id ON tracks(track_id);
            """)
            # Add missing columns to existing databases (migration)
            try:
                conn.execute("ALTER TABLE violations ADD COLUMN rider_count INTEGER DEFAULT 1")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                conn.execute("ALTER TABLE violations ADD COLUMN no_helmet_count INTEGER DEFAULT 1")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("ALTER TABLE violations ADD COLUMN helmet_statuses TEXT")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("ALTER TABLE violations ADD COLUMN head_boxes TEXT")
            except sqlite3.OperationalError:
                pass
            conn.commit()

    @contextmanager
    def _get_connection(self):
        """Get database connection with row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        """Convert a SQLite row to dict, parsing JSON fields."""
        result = dict(row)
        # Parse JSON fields
        if 'helmet_statuses' in result and result['helmet_statuses']:
            try:
                result['helmet_statuses'] = json.loads(result['helmet_statuses'])
            except json.JSONDecodeError:
                pass
        if 'head_boxes' in result and result['head_boxes']:
            try:
                result['head_boxes'] = json.loads(result['head_boxes'])
            except json.JSONDecodeError:
                pass
        return result

    def insert_violation(self, event: Dict[str, Any]) -> bool:
        """Insert a violation event."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO violations (
                        event_id, track_id, source_id, frame_index, timestamp,
                        helmet_status, association_confidence, plate_association_status,
                        plate_text, plate_confidence, review_status, evidence_dir, model_checkpoint,
                        updated_at, rider_count, no_helmet_count, helmet_statuses, head_boxes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event["event_id"],
                    event["track_id"],
                    event["source_id"],
                    event["frame_index"],
                    event["timestamp"],
                    event["helmet_status"],
                    event["association_confidence"],
                    event["plate_association_status"],
                    event.get("plate_text"),
                    event.get("plate_confidence"),
                    event.get("review_status", "pending"),
                    event.get("evidence_dir"),
                    event.get("model_checkpoint", ""),
                    datetime.now().isoformat(),
                    event.get("rider_count", 1),
                    event.get("no_helmet_count", 1),
                    json.dumps(event.get("helmet_statuses")) if event.get("helmet_statuses") else None,
                    json.dumps(event.get("head_boxes")) if event.get("head_boxes") else None
                ))
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to insert violation: {e}")
            return False

    def update_violation(self, event_id: str, updates: Dict[str, Any]) -> bool:
        """Update violation fields."""
        if not updates:
            return True

        try:
            fields = []
            values = []
            for key, value in updates.items():
                if key in ["review_status", "plate_text", "plate_confidence", "evidence_dir"]:
                    fields.append(f"{key} = ?")
                    values.append(value)

            if not fields:
                return True

            fields.append("updated_at = ?")
            values.append(datetime.now().isoformat())
            values.append(event_id)

            with self._get_connection() as conn:
                conn.execute(
                    f"UPDATE violations SET {', '.join(fields)} WHERE event_id = ?",
                    values
                )
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to update violation: {e}")
            return False

    def get_violation(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Get violation by event ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM violations WHERE event_id = ?", (event_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def get_violations(
        self,
        review_status: Optional[str] = None,
        source_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get violations with optional filters."""
        query = "SELECT * FROM violations WHERE 1=1"
        params = []

        if review_status:
            query += " AND review_status = ?"
            params.append(review_status)

        if source_id:
            query += " AND source_id = ?"
            params.append(source_id)

        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def add_evidence(self, event_id: str, evidence_type: str, file_path: str) -> bool:
        """Add evidence file reference."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO evidence (event_id, evidence_type, file_path)
                    VALUES (?, ?, ?)
                """, (event_id, evidence_type, file_path))
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to add evidence: {e}")
            return False

    def get_evidence(self, event_id: str) -> List[Dict[str, Any]]:
        """Get all evidence for an event."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence WHERE event_id = ?", (event_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def insert_track(self, track_info: Dict[str, Any]) -> bool:
        """Insert or update track information."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO tracks (
                        track_id, source_id, first_frame, last_frame,
                        total_frames, helmet_status, plate_association_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    track_info["track_id"],
                    track_info["source_id"],
                    track_info["first_frame"],
                    track_info["last_frame"],
                    track_info["total_frames"],
                    track_info.get("helmet_status"),
                    track_info.get("plate_association_status")
                ))
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to insert track: {e}")
            return False

    def get_tracks(self, source_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get track information."""
        query = "SELECT * FROM tracks"
        params = []

        if source_id:
            query += " WHERE source_id = ?"
            params.append(source_id)

        query += " ORDER BY first_frame"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        with self._get_connection() as conn:
            stats = {}

            # Total violations
            stats["total_violations"] = conn.execute(
                "SELECT COUNT(*) FROM violations"
            ).fetchone()[0]

            # By review status
            stats["by_review_status"] = dict(conn.execute("""
                SELECT review_status, COUNT(*) FROM violations GROUP BY review_status
            """).fetchall())

            # By source
            stats["by_source"] = dict(conn.execute("""
                SELECT source_id, COUNT(*) FROM violations GROUP BY source_id
            """).fetchall())

            # Total evidence files
            stats["total_evidence_files"] = conn.execute(
                "SELECT COUNT(*) FROM evidence"
            ).fetchone()[0]

            # Total tracks
            stats["total_tracks"] = conn.execute(
                "SELECT COUNT(*) FROM tracks"
            ).fetchone()[0]

            return stats

    def export_to_json(self, output_path: Path) -> bool:
        """Export all data to JSON."""
        try:
            with self._get_connection() as conn:
                violations = [self._row_to_dict(r) for r in conn.execute("SELECT * FROM violations").fetchall()]
                evidence = [dict(r) for r in conn.execute("SELECT * FROM evidence").fetchall()]
                tracks = [dict(r) for r in conn.execute("SELECT * FROM tracks").fetchall()]

            export_data = {
                "exported_at": datetime.now().isoformat(),
                "violations": violations,
                "evidence": evidence,
                "tracks": tracks
            }

            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)

            logger.info(f"Exported database to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to export database: {e}")
            return False


def create_database(config: Optional[Dict[str, Any]] = None) -> ViolationDatabase:
    """Factory function to create database."""
    return ViolationDatabase(config)