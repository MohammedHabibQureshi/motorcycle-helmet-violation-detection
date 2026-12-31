"""
Review Dialog for Helmet Violation Detection System GUI.
Provides interface for reviewing candidate samples.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import logging
from typing import Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
    QFormLayout, QComboBox, QTextEdit, QDialogButtonBox
)

from dataset_collector.collector import CandidateSample

logger = logging.getLogger(__name__)


class ReviewDialog(QDialog):
    """Dialog for reviewing candidate samples."""

    def __init__(self, sample: CandidateSample, parent=None):
        super().__init__(parent)
        self.sample = sample
        self.setWindowTitle(f"Review Sample: {sample.sample_id}")
        self.setMinimumSize(800, 600)
        self._setup_ui()
        self._load_sample()

    def _setup_ui(self):
        """Setup dialog UI."""
        layout = QVBoxLayout(self)

        # Image display area
        images_layout = QHBoxLayout()

        # Full frame
        self.full_frame_label = QLabel()
        self.full_frame_label.setMinimumSize(320, 240)
        self.full_frame_label.setAlignment(Qt.AlignCenter)
        self.full_frame_label.setStyleSheet("border: 1px solid #555; background: #222;")
        images_layout.addWidget(self.full_frame_label)

        # Crops
        crops_layout = QVBoxLayout()

        self.bike_crop_label = QLabel()
        self.bike_crop_label.setMinimumSize(320, 160)
        self.bike_crop_label.setAlignment(Qt.AlignCenter)
        self.bike_crop_label.setStyleSheet("border: 1px solid #555; background: #222;")
        crops_layout.addWidget(QLabel("Bike Crop"))
        crops_layout.addWidget(self.bike_crop_label)

        self.head_crop_label = QLabel()
        self.head_crop_label.setMinimumSize(320, 120)
        self.head_crop_label.setAlignment(Qt.AlignCenter)
        self.head_crop_label.setStyleSheet("border: 1px solid #555; background: #222;")
        crops_layout.addWidget(QLabel("Head Crop"))
        crops_layout.addWidget(self.head_crop_label)

        self.plate_crop_label = QLabel()
        self.plate_crop_label.setMinimumSize(320, 120)
        self.plate_crop_label.setAlignment(Qt.AlignCenter)
        self.plate_crop_label.setStyleSheet("border: 1px solid #555; background: #222;")
        crops_layout.addWidget(QLabel("Plate Crop"))
        crops_layout.addWidget(self.plate_crop_label)

        images_layout.addLayout(crops_layout)
        layout.addLayout(images_layout)

        # Metadata
        meta_group = QGroupBox("Sample Metadata")
        meta_layout = QFormLayout(meta_group)

        self.meta_labels = {}
        fields = [
            ("Sample ID", "sample_id"),
            ("Event ID", "event_id"),
            ("Track ID", "track_id"),
            ("Source", "source_id"),
            ("Timestamp", "timestamp"),
            ("Frame Index", "frame_index"),
            ("Helmet Status", "helmet_status"),
            ("Association Confidence", "association_confidence"),
            ("Plate Text", "plate_text"),
            ("Plate Confidence", "plate_confidence"),
            ("Model Checkpoint", "model_checkpoint"),
        ]

        for label, attr in fields:
            value_label = QLabel()
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            meta_layout.addRow(label + ":", value_label)
            self.meta_labels[attr] = value_label

        layout.addWidget(meta_group)

        # Review controls
        review_group = QGroupBox("Review Decision")
        review_layout = QVBoxLayout(review_group)

        self.status_combo = QComboBox()
        self.status_combo.addItems(["pending", "approved", "rejected", "uncertain"])
        self.status_combo.setCurrentText(self.sample.review_status)
        review_layout.addWidget(QLabel("Status:"))
        review_layout.addWidget(self.status_combo)

        review_layout.addWidget(QLabel("Notes:"))
        self.notes_edit = QTextEdit()
        self.notes_edit.setMaximumHeight(80)
        self.notes_edit.setPlainText(self.sample.review_notes)
        review_layout.addWidget(self.notes_edit)

        layout.addWidget(review_group)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load_sample(self):
        """Load sample data into UI."""
        # Load images
        self._load_image(self.sample.full_frame_path, self.full_frame_label, (320, 240))
        self._load_image(self.sample.bike_crop_path, self.bike_crop_label, (320, 160))
        self._load_image(self.sample.head_crop_path, self.head_crop_label, (320, 120))
        self._load_image(self.sample.plate_crop_path, self.plate_crop_label, (320, 120))

        # Load metadata
        for attr, label in self.meta_labels.items():
            value = getattr(self.sample, attr, "")
            if isinstance(value, float):
                label.setText(f"{value:.4f}")
            else:
                label.setText(str(value) if value else "N/A")

    def _load_image(self, path: str, label: QLabel, size: tuple):
        """Load and display image."""
        if path and Path(path).exists():
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                pixmap = pixmap.scaled(
                    size[0], size[1],
                    Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                label.setPixmap(pixmap)
                return
        label.setText("Image not available")

    def get_review_result(self) -> Tuple[str, str]:
        """Get review result."""
        return (
            self.status_combo.currentText(),
            self.notes_edit.toPlainText()
        )