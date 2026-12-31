"""
Live Monitor Widget for Helmet Violation Detection System GUI.
Provides real-time video feed with violation overlay.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import logging
import cv2
import numpy as np
from typing import Dict, Any, List

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy
)

logger = logging.getLogger(__name__)


class LiveMonitorWidget(QWidget):
    """Widget for live video monitoring."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_frame = None
        self.detections = []
        self._setup_ui()

    def _setup_ui(self):
        """Setup monitor UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Video display
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background: #111; border: 1px solid #333;")
        from PySide6.QtWidgets import QSizePolicy
        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )
        layout.addWidget(self.video_label)

        # Info bar
        info_layout = QHBoxLayout()

        self.fps_label = QLabel("FPS: --")
        self.frame_label = QLabel("Frame: --")
        self.detections_label = QLabel("Detections: --")
        self.violations_label = QLabel("Violations: --")

        for label in [self.fps_label, self.frame_label, self.detections_label, self.violations_label]:
            label.setStyleSheet("color: #aaa; font-family: monospace;")
            info_layout.addWidget(label)

        info_layout.addStretch()
        layout.addLayout(info_layout)

    def update_frame(self, frame: np.ndarray, info: dict):
        """Update displayed frame."""
        self.current_frame = frame
        self.detections = info.get("detections", [])

        # Draw annotations
        annotated = self._draw_annotations(frame.copy(), info)

        # Convert to QImage
        h, w = annotated.shape[:2]
        qimg = QImage(annotated.data, w, h, 3 * w, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg)

        # Scale to fit label
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled)

        # Update info
        self.fps_label.setText(f"FPS: {info.get('fps', 0):.1f}")
        self.frame_label.setText(f"Frame: {info.get('frame_index', 0)}")
        self.detections_label.setText(f"Detections: {len(self.detections)}")
        self.violations_label.setText(f"Violations: {info.get('violations_count', 0)}")

    def _draw_annotations(self, frame: np.ndarray, info: dict) -> np.ndarray:
        """Draw detection annotations on frame."""
        detections = info.get("detections", [])
        tracks = info.get("tracks", [])
        violations = info.get("violations", [])

        # Color map
        colors = {
            "BikeWithRider": (0, 255, 0),
            "NoHelmet": (0, 0, 255),
            "Helmet": (0, 255, 255),
            "Number_Plate": (255, 0, 255),
        }

        # Draw tracks
        for track in tracks:
            bbox = track.get("bbox_xyxy", [])
            track_id = track.get("track_id", -1)
            class_id = track.get("class_id", -1)

            class_name = ["BikeWithRider", "NoHelmet", "Helmet", "Number_Plate"][class_id] if 0 <= class_id <= 3 else "Unknown"
            color = colors.get(class_name, (255, 255, 255))

            if len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label
                label = f"ID:{track_id} {class_name}"
                if track.get("associated_head"):
                    head = track["associated_head"]
                    label += f" | {head.get('class_name','')} ({head.get('confidence',0):.2f})"
                if track.get("associated_plate"):
                    plate = track["associated_plate"]
                    label += f" | Plate ({plate.get('confidence',0):.2f})"

                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Highlight violations
        for viol in violations:
            bbox = viol.get("bike_box", [])
            if len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(frame, "VIOLATION: No Helmet", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame