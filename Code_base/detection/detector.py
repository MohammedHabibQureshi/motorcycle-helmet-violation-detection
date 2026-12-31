"""
Detection engine for Helmet Violation Detection System.
Loads YOLO model and performs inference on frames.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import List, Dict, Any, Optional, Union
import numpy as np
import torch
from ultralytics import YOLO

from settings import get_config


logger = logging.getLogger(__name__)


class Detection:
    """Structured detection result."""

    def __init__(
        self,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox_xyxy: List[float],
        frame_index: int
    ):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox_xyxy = bbox_xyxy  # [x1, y1, x2, y2]
        self.frame_index = frame_index

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": self.bbox_xyxy,
            "frame_index": self.frame_index
        }

    @classmethod
    def from_ultralytics(cls, box, frame_index: int, class_names: Dict[int, str]) -> "Detection":
        """Create Detection from Ultralytics result box."""
        class_id = int(box.cls.item())
        return cls(
            class_id=class_id,
            class_name=class_names.get(class_id, f"class_{class_id}"),
            confidence=float(box.conf.item()),
            bbox_xyxy=box.xyxy[0].tolist(),
            frame_index=frame_index
        )


class Detector:
    """YOLO-based object detector for helmet violation detection."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: Optional[float] = None,
        image_size: Optional[int] = None,
        device: Optional[str] = None
    ):
        config = get_config()
        model_config = config.get("model", {})

        self.model_path = model_path or model_config.get("path", "yolo11s.pt")
        self.confidence = confidence or model_config.get("confidence", 0.25)
        self.image_size = image_size or model_config.get("image_size", 512)
        self.device = device or model_config.get("device", "auto")

        # Verify class mapping
        self.expected_classes = config.get("classes", {})

        self.model: Optional[YOLO] = None
        self._load_model()

    def _load_model(self) -> None:
        """Load and verify the YOLO model."""
        logger.info(f"Loading model from: {self.model_path}")

        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        self.model = YOLO(self.model_path)

        # Verify class mapping
        model_names = self.model.names
        logger.info(f"Model classes: {model_names}")

        if len(model_names) != 4:
            logger.warning(f"Model has {len(model_names)} classes, expected 4")

        for class_id, expected_name in self.expected_classes.items():
            actual_name = model_names.get(class_id)
            if actual_name != expected_name:
                logger.warning(
                    f"Class mapping mismatch for ID {class_id}: "
                    f"expected '{expected_name}', got '{actual_name}'"
                )

        # Set device
        if self.device != "auto":
            self.model.to(self.device)
            logger.info(f"Model moved to device: {self.device}")
        else:
            # Auto-detect CUDA
            if torch.cuda.is_available():
                self.model.to("cuda")
                logger.info("Model moved to CUDA")
            else:
                self.model.to("cpu")
                logger.info("Model moved to CPU")

        logger.info("Model loaded successfully")

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> List[Detection]:
        """
        Run inference on a single frame.

        Args:
            frame: Input frame as numpy array (BGR format)
            frame_index: Frame index for tracking

        Returns:
            List of Detection objects
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Run inference
        results = self.model(
            frame,
            imgsz=self.image_size,
            conf=self.confidence,
            verbose=False
        )

        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    detection = Detection.from_ultralytics(
                        box, frame_index, self.expected_classes
                    )
                    detections.append(detection)

        logger.debug(f"Frame {frame_index}: {len(detections)} detections")
        return detections

    def detect_batch(self, frames: List[np.ndarray], frame_indices: List[int]) -> List[List[Detection]]:
        """
        Run inference on a batch of frames.

        Args:
            frames: List of frames as numpy arrays
            frame_indices: List of frame indices

        Returns:
            List of detection lists (one per frame)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Run batch inference
        results = self.model(
            frames,
            imgsz=self.image_size,
            conf=self.confidence,
            verbose=False
        )

        all_detections = []
        for i, (result, frame_index) in enumerate(zip(results, frame_indices)):
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    detection = Detection.from_ultralytics(
                        box, frame_index, self.expected_classes
                    )
                    detections.append(detection)
            all_detections.append(detections)
            logger.debug(f"Frame {frame_index}: {len(detections)} detections")

        return all_detections

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information for metadata."""
        if self.model is None:
            return {}

        return {
            "model_path": self.model_path,
            "model_name": Path(self.model_path).name,
            "classes": self.expected_classes,
            "confidence_threshold": self.confidence,
            "image_size": self.image_size,
            "device": str(self.model.device) if hasattr(self.model, 'device') else self.device
        }


def create_detector_from_config() -> Detector:
    """Factory function to create detector from config."""
    return Detector()