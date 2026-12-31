"""
OCR module for Helmet Violation Detection System.
"""

from .ocr_engine import OCREngine, create_ocr_engine
from .plate_format import validate_plate_text, annotate_ocr_result

__all__ = [
    "OCREngine",
    "create_ocr_engine",
    "validate_plate_text",
    "annotate_ocr_result",
]