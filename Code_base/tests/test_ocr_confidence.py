"""
Unit tests for OCR confidence handling (ocr/ocr_engine.py).

Covers spec section 25 unit-test requirements:
- Confidence handling (low-confidence -> review_needed)
- No guessing of unreadable plate characters (empty text when OCR finds nothing)
- Preprocessing behavior on small crops

These tests run without an OCR backend installed: the engine degrades to
the "not available" path, which is itself a required behavior.
"""

import numpy as np
import pytest

from ocr.ocr_engine import OCREngine, create_ocr_engine


@pytest.fixture
def disabled_engine():
    """Engine with OCR disabled - exercises the unavailable path."""
    return OCREngine(config={
        "enabled": False,
        "engine": "paddleocr",
        "confidence_threshold": 0.7,
        "manual_review_on_low_confidence": True,
    })


class TestEngineUnavailable:
    def test_recognize_without_backend_returns_empty(self, disabled_engine):
        crop = np.zeros((40, 120, 3), dtype=np.uint8)
        result = disabled_engine.recognize(crop)
        assert result["text"] == ""
        assert result["confidence"] == 0.0
        assert result["review_needed"] is True

    def test_recognize_includes_plate_format_fields(self, disabled_engine):
        # Validator is wired into every recognize() return path
        crop = np.zeros((40, 120, 3), dtype=np.uint8)
        result = disabled_engine.recognize(crop)
        assert result["plate_format_valid"] is False  # empty text is invalid
        assert result["plate_format_reason"] == "empty"
        assert result["plate_text_cleaned"] == ""
        assert result["review_needed"] is True

    def test_no_text_guessed_when_unavailable(self, disabled_engine):
        # Spec: never guess unreadable plate characters.
        crop = np.random.randint(0, 255, (40, 120, 3), dtype=np.uint8)
        result = disabled_engine.recognize(crop)
        assert result["text"] == ""

    def test_batch_recognition(self, disabled_engine):
        crops = [np.zeros((40, 120, 3), dtype=np.uint8) for _ in range(3)]
        results = disabled_engine.recognize_batch(crops)
        assert len(results) == 3
        assert all(r["review_needed"] for r in results)

    def test_factory_default_disabled(self):
        # config.yaml ships ocr.enabled=false
        engine = create_ocr_engine()
        assert engine.enabled is False


class TestPreprocessPlate:
    @pytest.fixture
    def engine(self):
        return OCREngine(config={"enabled": False})

    def test_small_crop_upscaled(self, engine):
        # 20x60 crop is below the 32/100 minimums -> must be upscaled
        small = np.full((20, 60, 3), 128, dtype=np.uint8)
        processed = engine.preprocess_plate(small)
        h, w = processed.shape[:2]
        assert h >= 32 or w >= 100  # at least one dimension meets the minimum

    def test_output_is_3_channel(self, engine):
        crop = np.full((40, 120, 3), 100, dtype=np.uint8)
        processed = engine.preprocess_plate(crop)
        assert processed.ndim == 3 and processed.shape[2] == 3

    def test_sufficient_size_unchanged_dims(self, engine):
        crop = np.full((64, 256, 3), 100, dtype=np.uint8)
        processed = engine.preprocess_plate(crop)
        assert processed.shape[0] == 64 and processed.shape[1] == 256
