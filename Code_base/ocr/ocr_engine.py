"""
OCR Engine Module for Helmet Violation Detection System.
Performs OCR on number plate crops with confidence handling.
Supports PaddleOCR and EasyOCR with fallback.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import Dict, Any, Optional, List, Tuple
import cv2
import numpy as np

from settings import get_ocr_config
from ocr.plate_format import annotate_ocr_result

logger = logging.getLogger(__name__)


class OCREngine:
    """
    OCR engine for number plate recognition.
    Supports multiple OCR backends with confidence handling.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or get_ocr_config()
        self.enabled = self.config.get("enabled", False)
        self.engine_name = self.config.get("engine", "paddleocr")
        self.confidence_threshold = self.config.get("confidence_threshold", 0.7)
        self.manual_review_on_low_confidence = self.config.get("manual_review_on_low_confidence", True)

        self._ocr = None
        self._initialized = False

        if self.enabled:
            self._initialize()

    def _initialize(self) -> None:
        """Initialize the OCR backend."""
        if self._initialized:
            return

        try:
            if self.engine_name == "paddleocr":
                self._init_paddleocr()
            elif self.engine_name == "easyocr":
                self._init_easyocr()
            else:
                logger.warning(f"Unknown OCR engine: {self.engine_name}, trying PaddleOCR")
                self._init_paddleocr()

            self._initialized = True
            logger.info(f"OCR engine initialized: {self.engine_name}")
        except Exception as e:
            logger.error(f"Failed to initialize OCR engine {self.engine_name}: {e}")
            self.enabled = False

    def _init_paddleocr(self) -> None:
        """Initialize PaddleOCR."""
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=False,  # Can be configured
                show_log=False
            )
            self._ocr_backend = "paddleocr"
        except ImportError:
            logger.warning("PaddleOCR not installed, falling back to EasyOCR")
            self._init_easyocr()

    def _init_easyocr(self) -> None:
        """Initialize EasyOCR."""
        try:
            import easyocr
            self._ocr = easyocr.Reader(['en'], gpu=False)
            self._ocr_backend = "easyocr"
        except ImportError:
            logger.error("Neither PaddleOCR nor EasyOCR is installed")
            self.enabled = False

    def recognize(self, plate_crop: np.ndarray) -> Dict[str, Any]:
        """
        Perform OCR on a plate crop.

        Args:
            plate_crop: Cropped plate image (BGR format)

        Returns:
            Dictionary with text, confidence, and review status
        """
        if not self.enabled or not self._initialized:
            result = {
                "text": "",
                "confidence": 0.0,
                "review_needed": True,
                "error": "OCR not available"
            }
            return annotate_ocr_result(result)

        try:
            if self._ocr_backend == "paddleocr":
                result = self._recognize_paddleocr(plate_crop)
            elif self._ocr_backend == "easyocr":
                result = self._recognize_easyocr(plate_crop)
            else:
                raise ValueError(f"Unknown OCR backend: {self._ocr_backend}")
        except Exception as e:
            logger.error(f"OCR recognition failed: {e}")
            result = {
                "text": "",
                "confidence": 0.0,
                "review_needed": True,
                "error": str(e)
            }
            return annotate_ocr_result(result)

        return annotate_ocr_result(result)

    def _recognize_paddleocr(self, image: np.ndarray) -> Dict[str, Any]:
        """Recognize text using PaddleOCR."""
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        result = self._ocr.ocr(rgb_image, cls=True)

        if not result or not result[0]:
            return {
                "text": "",
                "confidence": 0.0,
                "review_needed": True,
                "error": "No text detected"
            }

        # Extract best result
        best_text = ""
        best_confidence = 0.0

        for line in result[0]:
            if line and len(line) >= 2:
                text = line[1][0]
                conf = line[1][1]
                if conf > best_confidence:
                    best_confidence = conf
                    best_text = text

        review_needed = (
            self.manual_review_on_low_confidence and
            best_confidence < self.confidence_threshold
        )

        return {
            "text": best_text.strip(),
            "confidence": float(best_confidence),
            "review_needed": review_needed,
            "engine": "paddleocr"
        }

    def _recognize_easyocr(self, image: np.ndarray) -> Dict[str, Any]:
        """Recognize text using EasyOCR."""
        # EasyOCR expects RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self._ocr.readtext(rgb_image)

        if not results:
            return {
                "text": "",
                "confidence": 0.0,
                "review_needed": True,
                "error": "No text detected"
            }

        # Get best result
        best_text = ""
        best_confidence = 0.0

        for (bbox, text, conf) in results:
            if conf > best_confidence:
                best_confidence = conf
                best_text = text

        review_needed = (
            self.manual_review_on_low_confidence and
            best_confidence < self.confidence_threshold
        )

        return {
            "text": best_text.strip(),
            "confidence": float(best_confidence),
            "review_needed": review_needed,
            "engine": "easyocr"
        }

    def recognize_batch(self, plate_crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Recognize text on multiple plate crops."""
        return [self.recognize(crop) for crop in plate_crops]

    def preprocess_plate(self, plate_crop: np.ndarray) -> np.ndarray:
        """
        Preprocess plate crop for better OCR results.
        """
        # Resize if too small
        h, w = plate_crop.shape[:2]
        if h < 32 or w < 100:
            scale = max(32 / h, 100 / w)
            new_w, new_h = int(w * scale), int(h * scale)
            plate_crop = cv2.resize(plate_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # Convert to grayscale
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Denoise
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

        # Threshold
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Convert back to 3-channel for OCR
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def create_ocr_engine(config: Optional[Dict[str, Any]] = None) -> OCREngine:
    """Factory function to create OCR engine."""
    return OCREngine(config)