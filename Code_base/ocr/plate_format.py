"""
Plate format validation for Helmet Violation Detection System.

OCR output on traffic plates is noisy: an OCR engine may return fragments,
symbols, or garbage. This module validates whether an OCR read is *plausible*
as a vehicle number plate. It never guesses or repairs characters — an invalid
read is marked invalid (and the event flagged for manual review), not autocorrected.
That upholds the spec rule: do not guess unreadable plate characters.

Validation is deliberately permissive (variable lengths accepted, optional
separator/hyphen) because the system may be deployed on plates from several
regions. A read that fails validation is still stored with the event, but
flagged `plate_format_valid=False` so reviewers know not to trust it.
"""

import re
from typing import Dict, Any, Optional

# Plausible plate charset: A-Z, 0-9, spaces and hyphens between groups.
# OCR engines sometimes insert spaces or hyphens; those are tolerated,
# stripped for validation, and returned in the cleaned text.
_PLATE_STRIP_RE = re.compile(r"[\s\-_.]")
_PLATE_ALLOWED_RE = re.compile(r"^[A-Z0-9]+$")

# Length bounds for a plausible plate (covers Indian 4-10 char formats
# and many other regions; configured per deployment via config if needed).
MIN_PLATE_LENGTH = 4
MAX_PLATE_LENGTH = 12

# Characters OCR commonly confuses. Used ONLY to report suspicion, never to
# alter the text (no guessing / no auto-correction).
_AMBIGUOUS_PAIRS = {("O", "0"), ("I", "1"), ("8", "B"), ("5", "S"), ("2", "Z")}


def validate_plate_text(
    text: Optional[str],
    min_length: int = MIN_PLATE_LENGTH,
    max_length: int = MAX_PLATE_LENGTH,
) -> Dict[str, Any]:
    """
    Validate an OCR plate read without altering its characters.

    Args:
        text: Raw OCR text (may contain spaces/hyphens/other artifacts)
        min_length / max_length: plausible plate length bounds

    Returns:
        {
            "valid": bool,             # plausible as a plate string
            "cleaned": str,            # uppercased, separators stripped
            "reason": str | None,      # None when valid, else why invalid
            "has_ambiguous_chars": bool,
            "ambiguous_chars": [..],   # confusion-prone chars present
        }
    """
    result = {
        "valid": False,
        "cleaned": "",
        "reason": None,
        "has_ambiguous_chars": False,
        "ambiguous_chars": [],
    }

    if text is None:
        result["reason"] = "empty"
        return result

    cleaned = _PLATE_STRIP_RE.sub("", text.strip().upper())
    result["cleaned"] = cleaned

    if cleaned == "":
        result["reason"] = "empty"
        return result

    if not _PLATE_ALLOWED_RE.match(cleaned):
        # Contains characters that cannot appear on a plate (e.g. @, #, !)
        result["reason"] = "invalid_characters"
        return result

    if len(cleaned) < min_length:
        result["reason"] = "too_short"
        return result

    if len(cleaned) > max_length:
        result["reason"] = "too_long"
        return result

    result["valid"] = True

    # Ambiguous-character reporting (informational only, never corrected)
    ambiguous = sorted(
        {ch for pair in _AMBIGUOUS_PAIRS for ch in pair if ch in cleaned}
    )
    result["ambiguous_chars"] = ambiguous
    result["has_ambiguous_chars"] = len(ambiguous) > 0

    return result


def annotate_ocr_result(ocr_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Attach plate-format validation to an OCR result dict in place.

    Adds:
        plate_format_valid: bool
        plate_format_reason: Optional[str]
        plate_text_cleaned: str

    and forces review_needed=True when the read is invalid (an implausible
    read must not be trusted as fact).
    """
    if ocr_result is None:
        return None

    validation = validate_plate_text(ocr_result.get("text", ""))
    ocr_result["plate_format_valid"] = validation["valid"]
    ocr_result["plate_format_reason"] = validation["reason"]
    ocr_result["plate_text_cleaned"] = validation["cleaned"]

    if not validation["valid"]:
        ocr_result["review_needed"] = True

    return ocr_result
