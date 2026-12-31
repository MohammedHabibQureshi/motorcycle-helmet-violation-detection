"""
Class census: verify all 4 classes are detected on a video sample.
Counts detections per class across a frame range, plus per-frame presence.
Usage:
    python scripts/verify_classes.py <video_path> [max_frames] [step]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging

logging.basicConfig(level=logging.WARNING)  # quiet down INFO spam

import cv2
from collections import Counter

from detection.detector import Detector
from settings import get_model_config


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_classes.py <video_path> [max_frames] [step]")
        sys.exit(1)

    video_path = sys.argv[1]
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    config = get_model_config()
    detector = Detector(
        confidence=config.get("confidence", 0.25),
        image_size=config.get("image_size", 512)
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: could not open {video_path}")
        sys.exit(1)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path}")
    print(f"Total frames: {total}, sampling first {max_frames} frames (step {step})")
    print(f"Model classes: {detector.expected_classes}")
    print("-" * 60)

    class_counts = Counter()
    frames_with_class = Counter()
    frame_no = 0
    processed = 0

    while frame_no < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_no % step == 0:
            detections = detector.detect(frame, frame_no)
            classes_this_frame = set()
            for det in detections:
                class_counts[det.class_name] += 1
                classes_this_frame.add(det.class_name)
            for cls in classes_this_frame:
                frames_with_class[cls] += 1
            processed += 1

        frame_no += 1

    cap.release()

    print(f"\nProcessed {processed} frames")
    print(f"\n{'Class':<16} {'Detections':>12} {'Frames Present':>16} {'% of Frames':>12}")
    print("-" * 60)
    for class_id, class_name in sorted(detector.expected_classes.items()):
        count = class_counts.get(class_name, 0)
        present = frames_with_class.get(class_name, 0)
        pct = 100.0 * present / processed if processed else 0.0
        marker = " <-- MISSING" if count == 0 else ""
        print(f"{class_name:<16} {count:>12} {present:>16} {pct:>11.1f}%{marker}")

    print("-" * 60)
    missing = [n for n in detector.expected_classes.values() if class_counts.get(n, 0) == 0]
    if missing:
        print(f"RESULT: {len(detector.expected_classes) - len(missing)}/4 classes detected. MISSING: {missing}")
    else:
        print("RESULT: All 4 classes detected.")


if __name__ == "__main__":
    main()
