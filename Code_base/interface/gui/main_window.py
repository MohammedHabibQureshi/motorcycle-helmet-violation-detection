"""
Main Window for Helmet Violation Detection System GUI.
Provides live monitoring, violation review, and dataset management.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import logging
import numpy as np
import time
from typing import Dict, Any, List, Optional

from PySide6.QtCore import (
    Qt, QThread, Signal
)
from PySide6.QtGui import (
    QAction, QFont, QColor,
    QCloseEvent, QKeySequence, QShortcut
)
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QComboBox, QSpinBox,
    QCheckBox, QGroupBox,
    QFileDialog, QMessageBox,
    QStatusBar, QToolBar, QDockWidget,
    QTextEdit, QStyle,
    QApplication, QInputDialog
)

from settings import load_config, get_config
from video.runner import FrameProcessor

# Import widget classes from their respective modules
from .review_dialog import ReviewDialog
from .live_monitor import LiveMonitorWidget
from .statistics_widget import StatisticsWidget
from .settings_dialog import SettingsDialog

logger = logging.getLogger(__name__)


class VideoWorker(QThread):
    """Worker thread for video processing."""

    frame_ready = Signal(np.ndarray, dict)
    violation_detected = Signal(dict)
    stats_updated = Signal(dict)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        source: str,
        skip_frames: int = 0,
        enable_tracking: bool = True,
        enable_association: bool = True,
        enable_plate_association: bool = True,
        enable_violation: bool = True,
        enable_evidence: bool = True,
        enable_ocr: bool = True,
        enable_dataset: bool = True
    ):
        super().__init__()
        self.source = source
        self.skip_frames = skip_frames
        self.enable_tracking = enable_tracking
        self.enable_association = enable_association
        self.enable_plate_association = enable_plate_association
        self.enable_violation = enable_violation
        self.enable_evidence = enable_evidence
        self.enable_ocr = enable_ocr
        self.enable_dataset = enable_dataset
        self.running = False
        self.paused = False
        self.processor = None

    def run(self):
        """Run video processing."""
        self.running = True
        try:
            # Create detector
            from detection.detector import Detector
            detector = Detector(confidence=0.25, image_size=512)

            # Create video source
            from video.source import create_video_source
            video_source = create_video_source(self.source)

            # Create processor
            self.processor = FrameProcessor(
                source=video_source,
                detector=detector,
                show_preview=False,
                record_output=True,
                process_every_n_frames=max(1, self.skip_frames),
                frame_callback=self._on_frame,
                violation_callback=self._on_violation_event,
                enable_tracking=self.enable_tracking,
                enable_association=self.enable_association,
                enable_plate_association=self.enable_plate_association,
                enable_violation_detection=self.enable_violation,
                enable_evidence_capture=self.enable_evidence,
                enable_ocr=self.enable_ocr,
                enable_dataset_collection=self.enable_dataset
            )

            # Run processor (blocking)
            stats = self.processor.run()

            # Emit final stats
            self.stats_updated.emit(stats)
        except Exception as e:
            logger.error(f"Video processing error: {e}")
            self.error_occurred.emit(str(e))
        finally:
            self.running = False
            self.finished.emit()

    def _on_frame(self, frame: np.ndarray, tracks: list, frame_index: int):
        """Frame callback - called from FrameProcessor."""
        if not self.paused:
            info = {
                "frame_index": frame_index,
                "detections": tracks,
                "tracks": tracks,
                "violations": [],  # New violations are emitted via violation_detected
                "fps": self.processor.processed_count / max(1, time.time() - self.processor.start_time) if hasattr(self.processor, 'start_time') else 0,
                "violations_count": len(self.processor.violation_engine.get_all_events()) if self.processor.violation_engine else 0
            }
            self.frame_ready.emit(frame, info)

    def _on_violation_event(self, violation):
        """Violation callback - called from FrameProcessor when a violation is confirmed."""
        if not self.paused:
            try:
                self.violation_detected.emit(violation.to_dict())
            except Exception as e:
                logger.error(f"Failed to emit violation: {e}")

    def pause(self):
        """Pause processing."""
        self.paused = True

    def resume(self):
        """Resume processing."""
        self.paused = False

    def stop(self):
        """Stop processing."""
        self.running = False
        if self.processor:
            self.processor.stop()


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Helmet Violation Detection System")
        self.setMinimumSize(1200, 800)

        self.processor = None
        self.worker = None
        self.current_source = None

        self._setup_ui()
        self._setup_shortcuts()
        self._apply_dark_theme()

    def _setup_ui(self):
        """Setup main window UI."""
        # Central widget with tabs
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Live Monitor tab
        self.monitor = LiveMonitorWidget()
        self.tabs.addTab(self.monitor, "Live Monitor")

        # Statistics tab
        self.statistics = StatisticsWidget()
        self.tabs.addTab(self.statistics, "Statistics")

        # Create dock widgets
        self._create_controls_dock()
        self._create_logs_dock()

        # Menu bar
        self._create_menus()

        # Toolbar
        self._create_toolbar()

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _create_controls_dock(self):
        """Create controls dock widget."""
        dock = QDockWidget("Controls", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)

        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Source selection
        source_group = QGroupBox("Video Source")
        source_layout = QVBoxLayout(source_group)

        self.source_combo = QComboBox()
        self.source_combo.addItems([
            "File: croped-main.mp4",
            "File: VehicleHelmet_5.mp4",
            "Webcam (0)",
            "RTSP Stream..."
        ])
        source_layout.addWidget(self.source_combo)

        self.skip_frames_spin = QSpinBox()
        self.skip_frames_spin.setRange(0, 100)
        self.skip_frames_spin.setValue(0)
        source_layout.addWidget(QLabel("Skip Frames:"))
        source_layout.addWidget(self.skip_frames_spin)

        self.start_btn = QPushButton("Start Processing")
        self.start_btn.clicked.connect(self._start_processing)
        source_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._stop_processing)
        self.stop_btn.setEnabled(False)
        source_layout.addWidget(self.stop_btn)

        layout.addWidget(source_group)

        # Feature toggles
        features_group = QGroupBox("Features")
        features_layout = QVBoxLayout(features_group)

        self.tracking_check = QCheckBox("Tracking (ByteTrack)")
        self.tracking_check.setChecked(True)
        features_layout.addWidget(self.tracking_check)

        self.association_check = QCheckBox("Rider-Bike Association")
        self.association_check.setChecked(True)
        features_layout.addWidget(self.association_check)

        self.plate_assoc_check = QCheckBox("Plate-Bike Association")
        self.plate_assoc_check.setChecked(True)
        features_layout.addWidget(self.plate_assoc_check)

        self.violation_check = QCheckBox("Violation Detection")
        self.violation_check.setChecked(True)
        features_layout.addWidget(self.violation_check)

        self.evidence_check = QCheckBox("Evidence Capture")
        self.evidence_check.setChecked(False)
        features_layout.addWidget(self.evidence_check)

        self.ocr_check = QCheckBox("OCR")
        self.ocr_check.setChecked(True)
        features_layout.addWidget(self.ocr_check)

        self.dataset_check = QCheckBox("Dataset Collection")
        self.dataset_check.setChecked(False)
        features_layout.addWidget(self.dataset_check)

        layout.addWidget(features_group)

        # Quick actions
        actions_group = QGroupBox("Quick Actions")
        actions_layout = QVBoxLayout(actions_group)

        self.open_evidence_btn = QPushButton("Open Evidence Folder")
        self.open_evidence_btn.clicked.connect(self._open_evidence_folder)
        actions_layout.addWidget(self.open_evidence_btn)

        self.open_dataset_btn = QPushButton("Open Dataset Folder")
        self.open_dataset_btn.clicked.connect(self._open_dataset_folder)
        actions_layout.addWidget(self.open_dataset_btn)

        self.refresh_stats_btn = QPushButton("Refresh Statistics")
        self.refresh_stats_btn.clicked.connect(self.statistics.refresh)
        actions_layout.addWidget(self.refresh_stats_btn)

        layout.addWidget(actions_group)

        layout.addStretch()
        dock.setWidget(widget)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _create_logs_dock(self):
        """Create logs dock widget."""
        dock = QDockWidget("Logs", self)
        dock.setAllowedAreas(Qt.BottomDockWidgetArea)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Monospace", 9))
        dock.setWidget(self.log_text)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)

    def _create_menus(self):
        """Create menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Video...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._open_video_file)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        settings_action = QAction("&Settings...", self)
        settings_action.setShortcut(QKeySequence.Preferences)
        settings_action.triggered.connect(self._show_settings)
        file_menu.addAction(settings_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # View menu
        view_menu = menubar.addMenu("&View")

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")

        review_action = QAction("&Review Dataset...", self)
        review_action.triggered.connect(self._open_dataset_review)
        tools_menu.addAction(review_action)

        export_action = QAction("&Export Approved Dataset...", self)
        export_action.triggered.connect(self._export_dataset)
        tools_menu.addAction(export_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _create_toolbar(self):
        """Create toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.start_action = QAction(self.style().standardIcon(QStyle.SP_MediaPlay), "Start", self)
        self.start_action.triggered.connect(self._start_processing)
        toolbar.addAction(self.start_action)

        self.stop_action = QAction(self.style().standardIcon(QStyle.SP_MediaStop), "Stop", self)
        self.stop_action.triggered.connect(self._stop_processing)
        self.stop_action.setEnabled(False)
        toolbar.addAction(self.stop_action)

        toolbar.addSeparator()

        self.settings_action = QAction(self.style().standardIcon(QStyle.SP_FileDialogDetailedView), "Settings", self)
        self.settings_action.triggered.connect(self._show_settings)
        toolbar.addAction(self.settings_action)

    def _setup_shortcuts(self):
        """Setup keyboard shortcuts."""
        # Space to pause/resume
        pause_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        pause_shortcut.activated.connect(self._toggle_pause)

        # R to refresh stats
        refresh_shortcut = QShortcut(QKeySequence(Qt.Key_R), self)
        refresh_shortcut.activated.connect(self.statistics.refresh)

    def _apply_dark_theme(self):
        """Apply dark theme."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
                color: #d4d4d4;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #d4d4d4;
            }
            QTabWidget::pane {
                border: 1px solid #333;
                background: #252526;
            }
            QTabBar::tab {
                background: #2d2d2d;
                color: #aaa;
                padding: 8px 16px;
                border: 1px solid #333;
            }
            QTabBar::tab:selected {
                background: #1e1e1e;
                color: #fff;
                border-bottom-color: #1e1e1e;
            }
            QGroupBox {
                border: 1px solid #333;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #aaa;
            }
            QPushButton {
                background: #0e639c;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 3px;
            }
            QPushButton:hover {
                background: #1177bb;
            }
            QPushButton:pressed {
                background: #0d5a8a;
            }
            QPushButton:disabled {
                background: #333;
                color: #666;
            }
            QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
                background: #333;
                color: #fff;
                border: 1px solid #555;
                padding: 4px;
                border-radius: 2px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QTableWidget {
                background: #252526;
                color: #d4d4d4;
                gridline-color: #333;
                border: 1px solid #333;
            }
            QTableWidget::item:selected {
                background: #0e639c;
            }
            QHeaderView::section {
                background: #333;
                color: #fff;
                padding: 4px;
                border: 1px solid #555;
            }
            QScrollBar:vertical {
                background: #252526;
                width: 12px;
            }
            QScrollBar::handle:vertical {
                background: #555;
                min-height: 20px;
                border-radius: 6px;
            }
            QStatusBar {
                background: #007acc;
                color: white;
            }
            QDockWidget {
                titlebar-close-icon: url(close.png);
                titlebar-normal-icon: url(undock.png);
            }
            QDockWidget::title {
                background: #333;
                padding: 4px;
            }
            QTextEdit {
                background: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #333;
            }
        """)

    def _start_processing(self):
        """Start video processing."""
        source_text = self.source_combo.currentText()

        # Map source to path
        if "croped-main" in source_text:
            source = "D:/projects/Helmet-detection/model_training/code/HelmetViolation/videos/croped-main.mp4"
        elif "VehicleHelmet_5" in source_text:
            source = "D:/projects/Helmet-detection/model_training/code/HelmetViolation/videos/VehicleHelmet_5.mp4"
        elif "Webcam" in source_text:
            source = "0"
        elif "RTSP" in source_text:
            source, ok = QInputDialog.getText(self, "RTSP Stream", "Enter RTSP URL:")
            if not ok or not source:
                return
        else:
            source = source_text

        # Create and start worker
        self.worker = VideoWorker(
            source=source,
            skip_frames=self.skip_frames_spin.value(),
            enable_tracking=self.tracking_check.isChecked(),
            enable_association=self.association_check.isChecked(),
            enable_plate_association=self.plate_assoc_check.isChecked(),
            enable_violation=self.violation_check.isChecked(),
            enable_evidence=self.evidence_check.isChecked(),
            enable_ocr=self.ocr_check.isChecked(),
            enable_dataset=self.dataset_check.isChecked(),
        )
        self.worker.frame_ready.connect(self.monitor.update_frame)
        self.worker.violation_detected.connect(self._on_violation)
        self.worker.stats_updated.connect(self._on_stats)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.finished.connect(self._on_finished)

        self.worker.start()

        # Update UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.start_action.setEnabled(False)
        self.stop_action.setEnabled(True)
        self.status_bar.showMessage(f"Processing: {source_text}")
        self.current_source = source

    def _stop_processing(self):
        """Stop video processing."""
        if self.worker:
            self.worker.stop()
            self.worker.wait(5000)
            self.worker = None

        # Update UI
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.start_action.setEnabled(True)
        self.stop_action.setEnabled(False)
        self.status_bar.showMessage("Stopped")
        self.current_source = None

    def _toggle_pause(self):
        """Toggle pause/resume."""
        if self.worker:
            if self.worker.paused:
                self.worker.resume()
                self.status_bar.showMessage("Resumed")
            else:
                self.worker.pause()
                self.status_bar.showMessage("Paused")

    def _on_violation(self, violation: dict):
        """Handle violation detection."""
        self.status_bar.showMessage(f"Violation detected: {violation.get('event_id', 'unknown')}")
        logger.info(f"Violation: {violation}")

    def _on_stats(self, stats: dict):
        """Handle stats update."""
        pass  # Stats shown in monitor widget

    def _on_error(self, error: str):
        """Handle error."""
        QMessageBox.critical(self, "Error", error)
        self._stop_processing()

    def _on_finished(self):
        """Handle processing finished."""
        self._stop_processing()
        self.status_bar.showMessage("Processing complete")

    def _open_video_file(self):
        """Open video file dialog."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if path:
            self.source_combo.addItem(f"File: {Path(path).name}")
            self.source_combo.setCurrentIndex(self.source_combo.count() - 1)

    def _show_settings(self):
        """Show settings dialog."""
        dialog = SettingsDialog(self)
        dialog.exec()
        # Reload config
        load_config()
        self._update_ui_from_config()

    def _update_ui_from_config(self):
        """Update UI from config."""
        config = get_config()
        self.tracking_check.setChecked(config.get("tracking", {}).get("enabled", True))
        self.association_check.setChecked(config.get("association", {}).get("enabled", True))
        self.violation_check.setChecked(config.get("violation", {}).get("temporal_confirmation_enabled", True))
        self.evidence_check.setChecked(config.get("evidence", {}).get("enabled", True))
        self.ocr_check.setChecked(config.get("ocr", {}).get("enabled", False))
        self.dataset_check.setChecked(config.get("dataset", {}).get("collect_violations", True))

    def _open_evidence_folder(self):
        """Open evidence folder."""
        import subprocess
        path = "D:/projects/Helmet-detection/runtime_data/evidence"
        subprocess.Popen(f'explorer "{path}"')

    def _open_dataset_folder(self):
        """Open dataset folder."""
        import subprocess
        path = "D:/projects/Helmet-detection/runtime_data/candidate_crops"
        subprocess.Popen(f'explorer "{path}"')

    def _open_dataset_review(self):
        """Open dataset review tab."""
        self.tabs.setCurrentWidget(self.statistics)
        self.statistics.tabs.setCurrentIndex(1)  # Dataset tab

    def _export_dataset(self):
        """Export approved dataset."""
        self.statistics._export_approved()

    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(self, "About Helmet Violation Detection System",
            "Helmet Violation Detection System v1.0\n\n"
            "A modular system for detecting helmet violations on motorcycles.\n\n"
            "Features:\n"
            "• 4-class YOLO11s detection (BikeWithRider, NoHelmet, Helmet, Number_Plate)\n"
            "• ByteTrack tracking\n"
            "• Geometric + temporal rider-bike association\n"
            "• Plate-bike association\n"
            "• Temporal violation confirmation\n"
            "• Evidence capture with metadata\n"
            "• OCR for number plates\n"
            "• Dataset collection with human review workflow\n\n"
            "Built with PySide6, Ultralytics, OpenCV"
        )

    def closeEvent(self, event: QCloseEvent):
        """Handle window close."""
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "Processing is running. Stop and exit?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._stop_processing()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def run_gui():
    """Run the GUI application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Helmet Violation Detection")
    app.setApplicationVersion("1.0.0")

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(run_gui())