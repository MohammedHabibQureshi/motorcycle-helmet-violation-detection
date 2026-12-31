"""
Dataset Collector Module for Helmet Violation Detection System.
Collects candidate crops for future model training with human review workflow.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import json
import shutil
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import cv2
import numpy as np
import uuid

from settings import get_dataset_config
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CandidateSample:
    """Represents a candidate sample for dataset collection."""
    sample_id: str
    event_id: str
    track_id: int
    source_id: str
    timestamp: str
    frame_index: int

    # Crop paths
    head_crop_path: Optional[str] = None
    bike_crop_path: Optional[str] = None
    plate_crop_path: Optional[str] = None
    full_frame_path: Optional[str] = None

    # Metadata
    helmet_status: str = "unknown"  # "NoHelmet", "Helmet", "unknown"
    association_confidence: float = 0.0
    plate_text: Optional[str] = None
    plate_confidence: Optional[float] = None

    # Review status
    review_status: str = "pending"  # "pending", "approved", "rejected", "uncertain"
    review_notes: str = ""

    # Model info
    model_checkpoint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "event_id": self.event_id,
            "track_id": self.track_id,
            "source_id": self.source_id,
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
            "head_crop_path": self.head_crop_path,
            "bike_crop_path": self.bike_crop_path,
            "plate_crop_path": self.plate_crop_path,
            "full_frame_path": self.full_frame_path,
            "helmet_status": self.helmet_status,
            "association_confidence": self.association_confidence,
            "plate_text": self.plate_text,
            "plate_confidence": self.plate_confidence,
            "review_status": self.review_status,
            "review_notes": self.review_notes,
            "model_checkpoint": self.model_checkpoint
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateSample":
        return cls(**data)


class DatasetCollector:
    """
    Collects and manages candidate datasets for future training.
    Implements human review workflow: pending -> approved/rejected/uncertain.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_dataset_config()
        self.root_dir = Path(self.config.get("root", "D:/projects/Helmet-detection/runtime_data/candidate_crops"))

        # Create subdirectories
        self.pending_dir = self.root_dir / "pending_review"
        self.approved_dir = self.root_dir / "approved"
        self.rejected_dir = self.root_dir / "rejected"
        self.uncertain_dir = self.root_dir / "uncertain"
        self.export_dir = self.root_dir / "exports"

        for dir_path in [
            self.pending_dir,
            self.approved_dir,
            self.rejected_dir,
            self.uncertain_dir,
            self.export_dir
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Metadata file
        self.metadata_file = self.root_dir / "candidates_metadata.json"

        # Load existing metadata
        self.samples: Dict[str, CandidateSample] = {}
        self._load_metadata()

        # Settings
        self.collect_all = self.config.get("collect_all_candidates", False)
        self.collect_violations = self.config.get("collect_violations", True)
        self.collect_ambiguous = self.config.get("collect_ambiguous", True)
        self.max_samples_per_event = self.config.get("max_samples_per_event", 3)

        logger.info(f"DatasetCollector initialized with root: {self.root_dir}")

    def _load_metadata(self) -> None:
        """Load metadata from file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                for sample_data in data.get("samples", []):
                    sample = CandidateSample.from_dict(sample_data)
                    self.samples[sample.sample_id] = sample
                logger.info(f"Loaded {len(self.samples)} candidate samples")
            except Exception as e:
                logger.error(f"Failed to load metadata: {e}")

    def _save_metadata(self) -> None:
        """Save metadata to file."""
        try:
            data = {
                "version": "1.0",
                "updated": datetime.now().isoformat(),
                "samples": [s.to_dict() for s in self.samples.values()]
            }
            with open(self.metadata_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")

    def add_candidate(
        self,
        event: Dict[str, Any],
        frame: np.ndarray,
        tracked_detections: List[Dict[str, Any]],
        ocr_result: Optional[Dict[str, Any]] = None
    ) -> Optional[CandidateSample]:
        """
        Add a candidate sample from a violation event.

        Args:
            event: Violation event dictionary
            frame: Current frame
            tracked_detections: All tracked detections
            ocr_result: Optional OCR result for plate

        Returns:
            Created CandidateSample or None
        """
        event_id = event.get("event_id", "")
        track_id = event.get("track_id")

        # Find the bike track
        bike_track = None
        for det in tracked_detections:
            if det.get("track_id") == track_id and det.get("class_id") == 0:
                bike_track = det
                break

        if not bike_track:
            logger.warning(f"No bike track found for candidate collection")
            return None

        # Check if we should collect this
        helmet_status = event.get("helmet_status", "unknown")
        association_conf = event.get("association_confidence", 0.0)
        association_status = event.get("association_status", "none")

        should_collect = False
        if self.collect_violations and helmet_status == "NoHelmet":
            should_collect = True
        if self.collect_ambiguous and association_status == "ambiguous":
            should_collect = True
        if self.collect_all:
            should_collect = True

        if not should_collect:
            return None

        # Create sample
        sample_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().isoformat().replace(":", "-")

        sample = CandidateSample(
            sample_id=sample_id,
            event_id=event_id,
            track_id=track_id,
            source_id=event.get("source_id", ""),
            timestamp=timestamp,
            frame_index=event.get("frame_index", 0),
            helmet_status=helmet_status,
            association_confidence=association_conf,
            model_checkpoint=event.get("model_checkpoint", "")
        )

        # Add OCR result if available
        if ocr_result:
            sample.plate_text = ocr_result.get("text")
            sample.plate_confidence = ocr_result.get("confidence")

        # Save crops
        self._save_candidate_crops(sample, frame, bike_track)

        # Store sample
        self.samples[sample_id] = sample
        self._save_metadata()

        logger.info(f"Added candidate sample {sample_id} for event {event_id}")
        return sample

    def _save_candidate_crops(
        self,
        sample: CandidateSample,
        frame: np.ndarray,
        bike_track: Dict[str, Any]
    ) -> None:
        """Save crop images for candidate sample."""
        sample_dir = self.pending_dir / sample.sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Save bike crop
        bike_box = bike_track["bbox_xyxy"]
        bike_crop_path = self._save_crop(frame, bike_box, sample_dir / f"bike_{sample.sample_id}.jpg")
        sample.bike_crop_path = str(bike_crop_path)

        # Save head crop if available
        associated_head = bike_track.get("associated_head")
        if associated_head:
            head_crop_path = self._save_crop(
                frame, associated_head["bbox_xyxy"],
                sample_dir / f"head_{sample.sample_id}.jpg"
            )
            sample.head_crop_path = str(head_crop_path)

        # Save plate crop if available
        associated_plate = bike_track.get("associated_plate")
        if associated_plate:
            plate_crop_path = self._save_crop(
                frame, associated_plate["bbox_xyxy"],
                sample_dir / f"plate_{sample.sample_id}.jpg"
            )
            sample.plate_crop_path = str(plate_crop_path)

        # Save full frame
        full_frame_path = sample_dir / f"frame_{sample.sample_id}.jpg"
        cv2.imwrite(str(full_frame_path), frame)
        sample.full_frame_path = str(full_frame_path)

        # Save sample metadata
        meta_path = sample_dir / f"meta_{sample.sample_id}.json"
        with open(meta_path, 'w') as f:
            json.dump(sample.to_dict(), f, indent=2, default=str)

    def _save_crop(self, frame: np.ndarray, bbox: List[float], output_path: Path) -> Path:
        """Save a cropped region."""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]

        # Add padding
        pad = 10
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        if x2 <= x1 or y2 <= y1:
            placeholder = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.imwrite(str(output_path), placeholder)
            return output_path

        crop = frame[y1:y2, x1:x2].copy()
        cv2.imwrite(str(output_path), crop)
        return output_path

    def review_sample(self, sample_id: str, status: str, notes: str = "") -> bool:
        """
        Review a candidate sample.

        Args:
            sample_id: Sample ID to review
            status: "approved", "rejected", or "uncertain"
            notes: Optional review notes

        Returns:
            True if successful
        """
        if sample_id not in self.samples:
            logger.warning(f"Sample {sample_id} not found")
            return False

        sample = self.samples[sample_id]
        sample.review_status = status
        sample.review_notes = notes

        # Move to appropriate directory
        src_dir = self.pending_dir / sample_id
        if status == "approved":
            dst_dir = self.approved_dir / sample_id
        elif status == "rejected":
            dst_dir = self.rejected_dir / sample_id
        elif status == "uncertain":
            dst_dir = self.uncertain_dir / sample_id
        else:
            logger.warning(f"Invalid review status: {status}")
            return False

        if src_dir.exists():
            shutil.move(str(src_dir), str(dst_dir))

        self._save_metadata()
        logger.info(f"Sample {sample_id} reviewed as {status}")
        return True

    def get_pending_samples(self) -> List[CandidateSample]:
        """Get all pending review samples."""
        return [s for s in self.samples.values() if s.review_status == "pending"]

    def get_approved_samples(self) -> List[CandidateSample]:
        """Get all approved samples."""
        return [s for s in self.samples.values() if s.review_status == "approved"]

    def export_approved_dataset(
        self,
        export_name: str,
        format: str = "yolo"
    ) -> Optional[Path]:
        """
        Export approved samples as a training dataset.

        Args:
            export_name: Name for the export
            format: Export format ("yolo" or "coco")

        Returns:
            Path to exported dataset or None
        """
        approved = self.get_approved_samples()

        if not approved:
            logger.warning("No approved samples to export")
            return None

        export_path = self.export_dir / export_name
        export_path.mkdir(parents=True, exist_ok=True)

        if format == "yolo":
            return self._export_yolo(approved, export_path)
        else:
            logger.warning(f"Export format {format} not yet supported")
            return None

    def _export_yolo(self, samples: List[CandidateSample], export_path: Path) -> Path:
        """Export in YOLO format."""
        # Create directory structure
        images_dir = export_path / "images"
        labels_dir = export_path / "labels"
        images_dir.mkdir(exist_ok=True)
        labels_dir.mkdir(exist_ok=True)

        # Class mapping: 0=BikeWithRider, 1=NoHelmet, 2=Helmet, 3=Number_Plate
        class_map = {
            "BikeWithRider": 0,
            "NoHelmet": 1,
            "Helmet": 2,
            "Number_Plate": 3
        }

        # For now, create a simple dataset with the crops
        # In a real implementation, this would use the original annotations
        # This is a placeholder for the export structure
        readme = export_path / "README.md"
        with open(readme, 'w') as f:
            f.write(f"# Exported Dataset: {export_path.name}\n\n")
            f.write(f"Exported: {datetime.now().isoformat()}\n")
            f.write(f"Samples: {len(samples)}\n\n")
            f.write("## Structure\n")
            f.write("- images/ - Crop images\n")
            f.write("- labels/ - YOLO format labels (to be annotated)\n\n")
            f.write("## Classes\n")
            for name, idx in class_map.items():
                f.write(f"- {idx}: {name}\n")

        logger.info(f"Exported {len(samples)} samples to {export_path}")
        return export_path

    def get_statistics(self) -> Dict[str, Any]:
        """Get collection statistics."""
        stats = {
            "total": len(self.samples),
            "pending": len(self.get_pending_samples()),
            "approved": len(self.get_approved_samples()),
            "rejected": len([s for s in self.samples.values() if s.review_status == "rejected"]),
            "uncertain": len([s for s in self.samples.values() if s.review_status == "uncertain"]),
        }
        return stats


def create_dataset_collector(config: Optional[Dict[str, Any]] = None) -> DatasetCollector:
    """Factory function to create dataset collector."""
    return DatasetCollector(config)


# Import dataclass
from dataclasses import dataclass