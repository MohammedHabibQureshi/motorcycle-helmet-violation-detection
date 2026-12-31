"""
Unit tests for plate-format validation (ocr/plate_format.py).

Covers spec section 25 unit-test requirements:
- Plate-format validation (valid, invalid, edge cases)
- No guessing of unreadable characters (validator only flags, never repairs)
- Confidence handling (invalid reads force review_needed)
"""

import pytest

from ocr.plate_format import (
    validate_plate_text,
    annotate_ocr_result,
    MIN_PLATE_LENGTH,
    MAX_PLATE_LENGTH,
)


class TestValidatePlateText:
    def test_valid_clean_plate(self):
        # Classic format: letters + digits, no separators
        r = validate_plate_text("MH12AB1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH12AB1234"
        assert r["reason"] is None

    def test_valid_with_spaces(self):
        r = validate_plate_text("MH 12 AB 1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH12AB1234"

    def test_valid_with_hyphen(self):
        r = validate_plate_text("MH-12-AB-1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH12AB1234"

    def test_valid_with_mixed_separators(self):
        r = validate_plate_text("MH 12-AB.1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH12AB1234"

    def test_valid_case_insensitive(self):
        r = validate_plate_text("mh12ab1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH12AB1234"

    def test_valid_min_length(self):
        r = validate_plate_text("A1B2")
        assert r["valid"] is True

    def test_valid_max_length(self):
        r = validate_plate_text("A" * 12)
        assert r["valid"] is True

    def test_invalid_too_short(self):
        r = validate_plate_text("AB1")
        assert r["valid"] is False
        assert r["reason"] == "too_short"

    def test_invalid_too_long(self):
        r = validate_plate_text("A" * 13)
        assert r["valid"] is False
        assert r["reason"] == "too_long"

    def test_invalid_empty_string(self):
        r = validate_plate_text("")
        assert r["valid"] is False
        assert r["reason"] == "empty"

    def test_invalid_none(self):
        r = validate_plate_text(None)
        assert r["valid"] is False
        assert r["reason"] == "empty"

    def test_invalid_invalid_characters(self):
        for bad in ["MH12@B1234", "MH#12AB", "MH!AB", "MH?AB"]:
            r = validate_plate_text(bad)
            assert r["valid"] is False
            assert r["reason"] == "invalid_characters", f"failed for {bad}"

    def test_whitespace_only(self):
        r = validate_plate_text("   ")
        assert r["valid"] is False
        assert r["reason"] == "empty"

    def test_ambiguous_chars_reported_not_corrected(self):
        # O and 0 are confusable; validator reports them but does NOT change text
        r = validate_plate_text("MH0AB1234")
        assert r["valid"] is True
        assert r["cleaned"] == "MH0AB1234"
        assert "0" in r["ambiguous_chars"]
        assert r["has_ambiguous_chars"] is True

    def test_multiple_ambiguous_chars(self):
        r = validate_plate_text("I1O085")
        # Input has I,1,O,0,8,5 -> all in ambiguous pairs; S not in input
        assert set(r["ambiguous_chars"]) == {"I", "1", "O", "0", "8", "5"}
        assert r["has_ambiguous_chars"] is True

    def test_no_ambiguous_chars(self):
        r = validate_plate_text("ABCDEF")
        # B is in ambiguous pair (8,B) -> reported
        assert "B" in r["ambiguous_chars"]
        assert r["has_ambiguous_chars"] is True

    def test_no_ambiguous_chars_all_clean(self):
        # Letters not in any ambiguous pair
        r = validate_plate_text("JKLMNP")  # no 0/1/8/B/5/S/2/Z/O/I
        assert r["ambiguous_chars"] == []
        assert r["has_ambiguous_chars"] is False


class TestAnnotateOcrResult:
    def test_valid_read_passes(self):
        ocr = {"text": "MH12AB1234", "confidence": 0.9, "review_needed": False}
        annotate_ocr_result(ocr)
        assert ocr["plate_format_valid"] is True
        assert ocr["plate_format_reason"] is None
        assert ocr["plate_text_cleaned"] == "MH12AB1234"
        assert ocr["review_needed"] is False  # unchanged

    def test_invalid_read_forces_review(self):
        ocr = {"text": "MH@12AB", "confidence": 0.95, "review_needed": False}
        annotate_ocr_result(ocr)
        assert ocr["plate_format_valid"] is False
        assert ocr["plate_format_reason"] == "invalid_characters"
        assert ocr["review_needed"] is True  # forced

    def test_empty_read_forces_review(self):
        ocr = {"text": "", "confidence": 0.0, "review_needed": False}
        annotate_ocr_result(ocr)
        assert ocr["plate_format_valid"] is False
        assert ocr["review_needed"] is True

    def test_none_handled(self):
        ocr = {"text": None, "confidence": 0.0, "review_needed": False}
        annotate_ocr_result(ocr)
        assert ocr["plate_format_valid"] is False
        assert ocr["review_needed"] is True

    def test_already_review_needed_unchanged(self):
        ocr = {"text": "bad", "confidence": 0.3, "review_needed": True}
        annotate_ocr_result(ocr)
        assert ocr["review_needed"] is True

    def test_short_plate_flagged(self):
        ocr = {"text": "AB1", "confidence": 0.9, "review_needed": False}
        annotate_ocr_result(ocr)
        assert ocr["plate_format_valid"] is False
        assert ocr["plate_format_reason"] == "too_short"
        assert ocr["review_needed"] is True


class TestConfigurability:
    def test_custom_length_bounds(self):
        # Deployment may tighten or loosen bounds
        r = validate_plate_text("ABC", min_length=3, max_length=5)
        assert r["valid"] is True
        r = validate_plate_text("ABC", min_length=4, max_length=5)
        assert r["valid"] is False
        assert r["reason"] == "too_short"