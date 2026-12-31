# Helmet Violation Detection System - CLAUDE.md

## Project Overview
Build a complete, modular Helmet Violation Detection System that:
- Detects unhelmeted riders
- Associates them with motorcycles and number plates
- OCRs plate numbers
- Saves evidence for violations

**Input sources:** Prerecorded video, CCTV, RTSP, webcam  
**Two goals:** Functional application + technically defensible research project

## Project Structure
```
D:\projects\Helmet-detection\
├── Code_base\              # Application code (NEW)
├── model_training\         # Training assets, checkpoints, datasets
├── runtime_data\           # Generated data (evidence, DB, logs, crops)
└── CLAUDE.md               # This file
```

## Current State (Phases 0-7 Complete)
All core modules implemented and verified:
- Configuration (config.yaml, settings.py)
- Detection (YOLO wrapper with class mapping verification)
- Video sources (File, Webcam, RTSP with reconnection)
- Video recorder (Annotated output + EventClipRecorder)
- Frame processor (Main pipeline)
- Tracking (Ultralytics ByteTrack)
- Association (IoU, geometry, rider-bike, plate-bike) — **Persistent associator instances for temporal consistency**
- Violation engine (Temporal confirmation min 5 frames, 10s cooldown)
- Evidence capture (Crops, frames, clips with metadata)
- OCR engine (PaddleOCR/EasyOCR with confidence handling)
- Dataset collector (Human review workflow)
- Database (SQLite for violations, evidence, tracks, stats, JSON export)
- CLI (argparse with feature flags)

**Verified working:** End-to-end on `VehicleHelmet_5.mp4` (54,189 frames, 60.3 FPS, 343 violations), evidence capture, database persistence, candidate dataset collection (1,270 samples).

**Plate association fix — VERIFIED WORKING (2026-12-03):**
Root cause was two-layer: (1) `PlateBikeAssociation` was recreated per frame so temporal history was always empty, and (2) ByteTrack's `new_track_thresh=0.25` filtered out low-confidence plate detections (0.26-0.35) so they never got track IDs and were dropped by `parse_tracking_results`.
Fix: persistent associator instances + `parse_raw_detections()` in `tracking/tracker.py` extracts raw Number_Plate detections (class_id=3) from model output before tracking threshold filtering, feeds them to `plate_bike_associator.associate()`, history is stored, and `_post_process_plate_reassociation()` recovers plates after violation confirmation.
Verified result on VehicleHelmet_5.mp4: 3 violations with `plate_association_status="confirmed"` (conf ~0.85), 3 `plate_crop` JPGs on disk (57-119px wide), 3 "Post-process re-associated plate" log entries. Plate detection remains rare (~1-2% of frames) — most violations still show "none", which is expected with this checkpoint; the re-association path fires when a plate IS detected during the track's history window.

## Test Suite (Spec §25) - COMPLETE
**161 passing tests** in `Code_base/tests/`:
```bash
cd Code_base && python -m pytest tests/ -q
```

| File | Tests | Coverage |
|------|-------|----------|
| test_iou_geometry.py | 42 | IoU, IoA, center distance, containment, clipping |
| test_association.py | 33 | Rider-bike & plate-bike association, scoring, gates |
| test_violation_engine.py | 17 | Temporal voting, cooldown, duplicate prevention |
| test_ocr_confidence.py | 8 | Confidence handling, no-guessing, preprocessing |
| test_database.py | 11 | CRUD, statistics, JSON export (tmp_path isolated) |
| test_plate_format.py | 24 | Plate-format validation (ocr/plate_format.py) |
| test_pipeline_integration.py | 8 | Association→violation engine end-to-end |
| test_tracking.py | 18 | Tracking parsing, track lifecycle, TrackManager |

**Bugs found/fixed:**
1. `violation/violation_engine.py` - First-event cooldown bug (cooldown now only applies to repeat events)
2. `association/rider_bike_association.py` - No-heads path KeyError (now matches PlateBikeAssociation contract)
3. `config.yaml` - Duplicated storage block removed
4. `video/runner.py` + `association/plate_association.py` - Plate association temporal consistency: persistent PlateBikeAssociation instance + history storage + post-process re-association after violation confirmation. Fixes intermittent plate detection (confidence 0.26-0.35) causing `plate_association_status="none"` for all violations.

**New module:** `ocr/plate_format.py` - Validates OCR reads (length bounds, charset, ambiguous-char reporting). Never corrects/guesses characters; invalid reads force `review_needed=True`.

## Four-Class Architecture (IMMUTABLE)
| Class ID | Name | Meaning |
|----------|------|---------|
| 0 | BikeWithRider | Combined motorcycle+rider box |
| 1 | NoHelmet | Exposed rider head |
| 2 | Helmet | Helmet on head |
| 3 | Number_Plate | Motorcycle plate |

**Critical:** BikeWithRider is NOT separate person+motorcycle boxes. No person-to-motorcycle IoU possible from detector.

## Model Checkpoints
- **Initial:** `model_training/code/HelmetViolation/runs/detect/helmet_yolo11s_full_512/weights/best.pt`
- **Preserved:** Original `weights.pt`, Fine-tuned `best.pt` and `last.pt`

**Protection rules:** Never overwrite .pt, never delete checkpoints, never auto-retrain, use config for selection, record checkpoint per violation.

## Pending Tasks (Require User Direction)
1. **Phase 8:** PySide6 GUI implementation
2. **Phase 9:** Evaluation pipeline (precision/recall on annotated test set)
3. **RTSP/Webcam live testing** via GUI and CLI
4. **OCR integration testing** (install paddleocr/easyocr, test --ocr flag)
5. **ADR documents** for key architectural decisions
6. **Scenario tests** (12 from spec §25) + dataset-collector/evidence-capture unit tests
7. Compare original vs fine-tuned checkpoints on identical eval videos
8. ~~Plate association validation~~ — DONE, verified working (see "Plate association fix" above)

## Key Config (config.yaml)
```yaml
model:
  path: "D:/projects/Helmet-detection/model_training/code/HelmetViolation/runs/detect/helmet_yolo11s_full_512/weights/best.pt"
  confidence: 0.25
  image_size: 512
violation:
  minimum_confirmed_frames: 5
  event_cooldown_seconds: 10
ocr:
  enabled: false  # Set true after installing paddleocr/easyocr
storage:
  root: "D:/projects/Helmet-detection/runtime_data"
```

## Resume Commands
```powershell
# Run tests
cd D:\projects\Helmet-detection\Code_base
python -m pytest tests/ -q

# Run application on the verified test video (headless, ~15 min for 54k frames)
python -m interface.cli --source "D:\projects\Helmet-detection\model_training\code\HelmetViolation\videos\VehicleHelmet_5.mp4" --no-record

# Run with preview window (slower)
# Use --skip-frames N to process every Nth frame for faster processing
# e.g., --skip-frames 3 processes 25% of frames
python -m interface.cli --source "D:\path\to\video.mp4" --show

# Run with frame skipping for faster processing
python -m interface.cli --source "D:\videos\sample.mp4" --show --skip-frames 3

# Run with OCR (paddleocr installed; note paddle requires protobuf 3.20.2 / numpy 1.26.4)
python -m interface.cli --source "D:\path\to\video.mp4" --ocr --no-record
```

**Expected results on VehicleHelmet_5.mp4:** ~340 violations, ~60 FPS processing, 3+ violations with `plate_association_status="confirmed"` and `plate_crop` JPGs in `runtime_data\evidence\event_*\`. Violations with status "none" are expected — plate detections are rare (~1-2% of frames) with the current checkpoint.

## Security Constraints (MUST REMAIN IN EFFECT)
- Never overwrite .pt files
- Never delete checkpoints
- Never replace weights.pt automatically
- Never retrain on app start
- Use selected checkpoint via config
- Record model version per violation
- Four-class mapping immutable
- No IoU as sole association
- No violation from NoHelmet alone
- No plate association by proximity only
- One violation event per track (not per frame)
- No guessing unreadable plate characters
- No hardcoded camera passwords
- No overwriting source videos
- No unsupported performance claims
- No silently swallowing exceptions