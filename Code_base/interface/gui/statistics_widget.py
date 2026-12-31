"""
Statistics Widget for Helmet Violation Detection System GUI.
Provides statistics dashboard for violations and dataset collection.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import logging
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QHBoxLayout,
    QPushButton, QTextEdit, QMessageBox, QDialog
)

from settings import get_config
from dataset_collector.collector import create_dataset_collector
from storage.database import ViolationDatabase

logger = logging.getLogger(__name__)


class StatisticsWidget(QWidget):
    """Widget for displaying statistics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.db = ViolationDatabase()
        self.collector = create_dataset_collector()
        self._setup_ui()
        self.refresh()

    def _setup_ui(self):
        """Setup statistics UI."""
        layout = QVBoxLayout(self)

        # Tabs for different statistics
        tabs = QTabWidget()

        # Violations tab
        violations_widget = QWidget()
        violations_layout = QVBoxLayout(violations_widget)

        self.violations_table = QTableWidget()
        self.violations_table.setColumnCount(8)
        self.violations_table.setHorizontalHeaderLabels([
            "ID", "Event ID", "Track ID", "Source", "Frame", "Timestamp", "Confidence", "Review Status"
        ])
        self.violations_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.violations_table.setSelectionBehavior(QTableWidget.SelectRows)
        violations_layout.addWidget(self.violations_table)

        tabs.addTab(violations_widget, "Violations")

        # Dataset tab
        dataset_widget = QWidget()
        dataset_layout = QVBoxLayout(dataset_widget)

        self.dataset_table = QTableWidget()
        self.dataset_table.setColumnCount(8)
        self.dataset_table.setHorizontalHeaderLabels([
            "Sample ID", "Event ID", "Track ID", "Source", "Helmet Status", "Assoc. Conf.", "Plate Text", "Review Status"
        ])
        self.dataset_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.dataset_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.dataset_table.doubleClicked.connect(self._on_sample_double_click)
        dataset_layout.addWidget(self.dataset_table)

        # Dataset controls
        dataset_controls = QHBoxLayout()
        self.refresh_dataset_btn = QPushButton("Refresh")
        self.refresh_dataset_btn.clicked.connect(self.refresh)
        self.review_btn = QPushButton("Review Selected")
        self.review_btn.clicked.connect(self._review_selected)
        self.export_btn = QPushButton("Export Approved")
        self.export_btn.clicked.connect(self._export_approved)
        dataset_controls.addWidget(self.refresh_dataset_btn)
        dataset_controls.addWidget(self.review_btn)
        dataset_controls.addWidget(self.export_btn)
        dataset_controls.addStretch()
        dataset_layout.addLayout(dataset_controls)

        tabs.addTab(dataset_widget, "Dataset Collection")

        # Summary tab
        summary_widget = QWidget()
        summary_layout = QVBoxLayout(summary_widget)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setFont(QFont("Monospace", 10))
        summary_layout.addWidget(self.summary_text)

        tabs.addTab(summary_widget, "Summary")

        layout.addWidget(tabs)
        self.tabs = tabs

    def refresh(self):
        """Refresh all statistics."""
        self._load_violations()
        self._load_dataset()
        self._update_summary()

    def _load_violations(self):
        """Load violations into table."""
        violations = self.db.get_violations(limit=1000)
        self.violations_table.setRowCount(len(violations))

        for row, viol in enumerate(violations):
            items = [
                str(viol.get("id", "")),
                viol.get("event_id", ""),
                str(viol.get("track_id", "")),
                viol.get("source_id", ""),
                str(viol.get("frame_index", "")),
                viol.get("timestamp", ""),
                f"{viol.get('association_confidence', 0):.4f}",
                viol.get("review_status", ""),
            ]
            for col, item_text in enumerate(items):
                item = QTableWidgetItem(item_text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.violations_table.setItem(row, col, item)

    def _load_dataset(self):
        """Load dataset samples into table."""
        samples = self.collector.samples.values()
        self.dataset_table.setRowCount(len(samples))

        for row, sample in enumerate(samples):
            items = [
                sample.sample_id,
                sample.event_id,
                str(sample.track_id),
                sample.source_id,
                sample.helmet_status,
                f"{sample.association_confidence:.4f}",
                sample.plate_text or "N/A",
                sample.review_status,
            ]
            for col, item_text in enumerate(items):
                item = QTableWidgetItem(item_text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                # Color code by review status
                if sample.review_status == "approved":
                    item.setBackground(QColor(0, 100, 0))
                elif sample.review_status == "rejected":
                    item.setBackground(QColor(100, 0, 0))
                elif sample.review_status == "uncertain":
                    item.setBackground(QColor(100, 100, 0))
                self.dataset_table.setItem(row, col, item)

    def _update_summary(self):
        """Update summary text."""
        stats = self.collector.get_statistics()
        db_stats = self.db.get_statistics()
        viol_count = db_stats.get("total_violations", 0)

        summary = f"""=== SYSTEM STATISTICS ===

Violations Database:
  Total Violations: {viol_count}

Dataset Collection:
  Total Samples: {stats['total']}
  Pending Review: {stats['pending']}
  Approved: {stats['approved']}
  Rejected: {stats['rejected']}
  Uncertain: {stats['uncertain']}

Model: {get_config().get('model', {}).get('path', 'Unknown')}
"""
        self.summary_text.setPlainText(summary)

    def _on_sample_double_click(self, index):
        """Handle double-click on sample."""
        self._review_selected()

    def _review_selected(self):
        """Review selected sample."""
        current_row = self.dataset_table.currentRow()
        if current_row < 0:
            return

        sample_id_item = self.dataset_table.item(current_row, 0)
        if not sample_id_item:
            return

        sample_id = sample_id_item.text()
        sample = self.collector.samples.get(sample_id)
        if not sample:
            return

        # Import here to avoid circular import
        from .review_dialog import ReviewDialog

        dialog = ReviewDialog(sample, self)
        if dialog.exec() == QDialog.Accepted:
            status, notes = dialog.get_review_result()
            self.collector.review_sample(sample_id, status, notes)
            self.refresh()

    def _export_approved(self):
        """Export approved samples."""
        export_name = f"helmet_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        path = self.collector.export_approved_dataset(export_name)
        if path:
            QMessageBox.information(self, "Export Complete", f"Dataset exported to:\n{path}")
        else:
            QMessageBox.warning(self, "Export Failed", "No approved samples to export.")