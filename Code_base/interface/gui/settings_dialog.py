"""
Settings Dialog for Helmet Violation Detection System GUI.
Provides configuration interface for all system settings.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import logging
import yaml
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QTabWidget, QWidget, QFormLayout,
    QLineEdit, QPushButton, QHBoxLayout, QDoubleSpinBox,
    QSpinBox, QCheckBox, QComboBox, QDialogButtonBox,
    QFileDialog, QMessageBox
)

from settings import load_config, get_config

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Settings dialog for configuration."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumSize(500, 400)
        self.config = get_config()
        self._setup_ui()
        self._load_config()

    def _setup_ui(self):
        """Setup settings UI."""
        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        # Model settings
        model_tab = QWidget()
        model_layout = QFormLayout(model_tab)

        self.model_path = QLineEdit()
        self.model_path.setReadOnly(True)
        self.browse_model_btn = QPushButton("Browse...")
        self.browse_model_btn.clicked.connect(self._browse_model)
        model_path_layout = QHBoxLayout()
        model_path_layout.addWidget(self.model_path)
        model_path_layout.addWidget(self.browse_model_btn)
        model_layout.addRow("Model Path:", model_path_layout)

        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.01, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        model_layout.addRow("Confidence Threshold:", self.confidence_spin)

        self.img_size_spin = QSpinBox()
        self.img_size_spin.setRange(256, 1280)
        self.img_size_spin.setSingleStep(32)
        model_layout.addRow("Image Size:", self.img_size_spin)

        tabs.addTab(model_tab, "Model")

        # Detection settings
        det_tab = QWidget()
        det_layout = QFormLayout(det_tab)

        self.tracking_check = QCheckBox("Enable Tracking")
        det_layout.addRow(self.tracking_check)

        self.association_check = QCheckBox("Enable Association")
        det_layout.addRow(self.association_check)

        self.violation_check = QCheckBox("Enable Violation Detection")
        det_layout.addRow(self.violation_check)

        self.evidence_check = QCheckBox("Enable Evidence Capture")
        det_layout.addRow(self.evidence_check)

        self.ocr_check = QCheckBox("Enable OCR")
        det_layout.addRow(self.ocr_check)

        self.dataset_check = QCheckBox("Enable Dataset Collection")
        det_layout.addRow(self.dataset_check)

        tabs.addTab(det_tab, "Detection")

        # Violation settings
        viol_tab = QWidget()
        viol_layout = QFormLayout(viol_tab)

        self.min_frames_spin = QSpinBox()
        self.min_frames_spin.setRange(1, 100)
        viol_layout.addRow("Min Confirmed Frames:", self.min_frames_spin)

        self.cooldown_spin = QSpinBox()
        self.cooldown_spin.setRange(1, 300)
        viol_layout.addRow("Event Cooldown (s):", self.cooldown_spin)

        tabs.addTab(viol_tab, "Violations")

        # OCR settings
        ocr_tab = QWidget()
        ocr_layout = QFormLayout(ocr_tab)

        self.ocr_engine_combo = QComboBox()
        self.ocr_engine_combo.addItems(["easyocr", "paddleocr"])
        ocr_layout.addRow("OCR Engine:", self.ocr_engine_combo)

        self.ocr_conf_spin = QDoubleSpinBox()
        self.ocr_conf_spin.setRange(0.1, 1.0)
        self.ocr_conf_spin.setSingleStep(0.05)
        self.ocr_conf_spin.setDecimals(2)
        ocr_layout.addRow("OCR Confidence Threshold:", self.ocr_conf_spin)

        tabs.addTab(ocr_tab, "OCR")

        layout.addWidget(tabs)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Apply
        )
        buttons.accepted.connect(self._save_and_accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(self._save_config)
        layout.addWidget(buttons)

    def _load_config(self):
        """Load config into UI."""
        model_cfg = self.config.get("model", {})
        self.model_path.setText(model_cfg.get("path", ""))
        self.confidence_spin.setValue(model_cfg.get("confidence", 0.25))
        self.img_size_spin.setValue(model_cfg.get("image_size", 512))

        self.tracking_check.setChecked(self.config.get("tracking", {}).get("enabled", True))
        self.association_check.setChecked(self.config.get("association", {}).get("enabled", True))
        self.violation_check.setChecked(self.config.get("violation", {}).get("temporal_confirmation_enabled", True))
        self.evidence_check.setChecked(self.config.get("evidence", {}).get("enabled", True))
        self.ocr_check.setChecked(self.config.get("ocr", {}).get("enabled", False))
        self.dataset_check.setChecked(self.config.get("dataset", {}).get("collect_violations", True))

        self.min_frames_spin.setValue(self.config.get("violation", {}).get("minimum_confirmed_frames", 5))
        self.cooldown_spin.setValue(self.config.get("violation", {}).get("event_cooldown_seconds", 10))

        self.ocr_engine_combo.setCurrentText(self.config.get("ocr", {}).get("engine", "easyocr"))
        self.ocr_conf_spin.setValue(self.config.get("ocr", {}).get("confidence_threshold", 0.7))

    def _browse_model(self):
        """Browse for model file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "PyTorch Models (*.pt);;All Files (*)"
        )
        if path:
            self.model_path.setText(path)

    def _save_config(self):
        """Save config from UI."""
        self.config.setdefault("model", {})["path"] = self.model_path.text()
        self.config["model"]["confidence"] = self.confidence_spin.value()
        self.config["model"]["image_size"] = self.img_size_spin.value()

        self.config.setdefault("tracking", {})["enabled"] = self.tracking_check.isChecked()
        self.config.setdefault("association", {})["enabled"] = self.association_check.isChecked()
        self.config.setdefault("violation", {})["temporal_confirmation_enabled"] = self.violation_check.isChecked()
        self.config.setdefault("evidence", {})["enabled"] = self.evidence_check.isChecked()
        self.config.setdefault("ocr", {})["enabled"] = self.ocr_check.isChecked()
        self.config.setdefault("dataset", {})["collect_violations"] = self.dataset_check.isChecked()

        self.config["violation"]["minimum_confirmed_frames"] = self.min_frames_spin.value()
        self.config["violation"]["event_cooldown_seconds"] = self.cooldown_spin.value()

        self.config["ocr"]["engine"] = self.ocr_engine_combo.currentText()
        self.config["ocr"]["confidence_threshold"] = self.ocr_conf_spin.value()

        # Save to file
        config_path = Path(__file__).parent.parent.parent.parent / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)

        logger.info("Configuration saved")

    def _save_and_accept(self):
        """Save config and accept."""
        self._save_config()
        self.accept()