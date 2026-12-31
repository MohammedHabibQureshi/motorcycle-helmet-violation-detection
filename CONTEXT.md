# CONTEXT.md

## Helmet Violation Detection System - Project Context

**Project Root:** `D:\projects\Helmet-detection`  
**Application Directory:** `D:\projects\Helmet-detection\Code_base`  
**Model Training Directory:** `D:\projects\Helmet-detection\model_training`  
**Runtime Data Directory:** `D:\projects\Helmet-detection\runtime_data`

---

## Project Overview

A complete, modular Helmet Violation Detection System that processes:
- Prerecorded traffic videos
- Live CCTV cameras
- RTSP camera streams
- Webcam input for testing

**Core Objective:** Detect a rider who is not wearing a helmet, associate that rider with the correct motorcycle, identify the number plate belonging to that motorcycle, extract the plate number using OCR, and save reliable evidence of the violation.

---

## Four-Class Detection Architecture

The model uses exactly four classes (do not change without explicit evidence-based reason):

| Class ID | Class Name | Meaning |
|---|---|---|
| 0 | `BikeWithRider` | Combined bounding box around motorcycle and rider |
| 1 | `NoHelmet` | Exposed rider head without a helmet |
| 2 | `Helmet` | Helmet detected on a rider's head |
| 3 | `Number_Plate` | Motorcycle number plate |

**Critical Constraint:** `BikeWithRider` is a combined motorcycle-plus-rider detection. It is NOT an independent motorcycle box and an independent person box. The application cannot directly calculate person-to-motorcycle IoU from this detector.

---

## Model Checkpoints

### Primary Checkpoint (Initial Application Model)
```
D:\projects\Helmet-detection\model_training\code\HelmetViolation\runs\detect\helmet_yolo11s_full_512\weights\best.pt
```

### Other Preserved Checkpoints
- Original: `D:\projects\Helmet-detection\model_training\code\HelmetViolation\models\weights.pt`
- Fine-tuned: `D:\projects\Helmet-detection\model_training\code\HelmetViolation\runs\detect\helmet_yolo11s_plate_finetune_v1\weights\best.pt`
- Fine-tuned last: `D:\projects\Helmet-detection\model_training\code\HelmetViolation\runs\detect\helmet_yolo11s_plate_finetune_v1\weights\last.pt`

**Checkpoint Protection Rules:**
- Never overwrite existing `.pt` files
- Never delete previous checkpoints
- Never replace `weights.pt` automatically
- Never retrain automatically when application starts
- Use selected checkpoint through configuration file
- Record model checkpoint/version used for each violation

---

## Historical Training Results

### Original YOLO11s Full Training (100 epochs, imgsz=512)
| Metric | Result |
|---|---:|
| Precision | 0.811 |
| Recall | 0.894 |
| mAP50 | 0.857 |
| mAP50-95 | 0.607 |

### Fine-tuned Model (23 epochs, best epoch 8)
| Metric | Result |
|---|---:|
| Precision | 0.809 |
| Recall | 0.879 |
| mAP50 | 0.866 |
| mAP50-95 | 0.608 |

**Decision:** Use original full-training checkpoint as initial model. Fine-tuned model preserved for future comparison.

---

## Dataset History

### Modified V2 Dataset (`datasets/helmet_violation_v2_balanced`)
| Split | Images | Labels |
|---|---:|---:|
| Train | 1,844 | 1,844 |
| Validation | 507 | 507 |
| Test | 253 | 253 |
| Total | 2,604 | 2,604 |

---

## Environment

| Component | Version / Specification |
|---|---|
| OS | Windows 11 Home |
| Python | 3.11.9 |
| Ultralytics | 8.4.174 |
| PyTorch | 2.14.1+cu126 |
| GPU | NVIDIA RTX 3050 Laptop GPU (6 GB VRAM) |
| CUDA | Available |

---

## Current Implementation Status (Phases 0-7 Complete)

### Implemented Modules
1. **Configuration** (`config.yaml`, `settings.py`) - Complete
2. **Detection** (`detection/detector.py`) - YOLO wrapper with class mapping verification
3. **Video Sources** (`video/source.py`) - File, Webcam, RTSP with reconnection
4. **Video Recorder** (`video/recorder.py`) - Annotated output + EventClipRecorder with circular buffer
5. **Frame Processor** (`video/runner.py`) - Main engine integrating all components
6. **Tracking** (`tracking/tracker.py`) - Ultralytics ByteTrack integration
7. **Association - IoU** (`association/iou.py`) - IoU, IOA, center distance, containment, overlap
8. **Association - Geometry** (`association/geometry.py`) - Head-bike and plate-bike compatibility scoring
9. **Association - Rider-Bike** (`association/rider_bike_association.py`) - Temporal association with ambiguity handling
10. **Association - Plate-Bike** (`association/plate_association.py`) - Temporal plate association
11. **Violation Engine** (`violation/violation_engine.py`) - Temporal confirmation (min 5 frames), cooldown
12. **Evidence Capture** (`evidence/capture.py`) - Crops, frames, clips with metadata JSON
13. **OCR Engine** (`ocr/ocr_engine.py`) - PaddleOCR/EasyOCR with preprocessing and confidence handling
14. **Dataset Collector** (`dataset_collector/collector.py`) - Human review workflow (pending → approved/rejected/uncertain)
15. **Database** (`storage/database.py`) - SQLite for violations, evidence, tracks, statistics, JSON export
16. **CLI** (`interface/cli.py`) - argparse with all feature flags

### Verified Working
- Config loading
- All module imports
- End-to-end processing on `croped-main.mp4` and `VehicleHelmet_5.mp4`
- Violation detection with temporal confirmation
- Evidence capture (head crop, bike crop, full frame, video clip)
- Candidate dataset collection (147 pending review samples)
- Database persistence (48 violations, 165 evidence files)

---

## Test Suite (Spec Section 25)

**161 passing tests** in `Code_base/tests/` (run: `cd Code_base && python -m pytest tests/ -q`):

| File | Tests | Covers |
|---|---:|---|
| `test_iou_geometry.py` | 42 | IoU, IoA, center distance, containment, clipping, expansion |
| `test_association.py` | 33 | Rider-bike & plate-bike association, scoring, gates |
| `test_violation_engine.py` | 17 | Temporal voting, cooldown/duplicate prevention, event fields |
| `test_ocr_confidence.py` | 8 | Confidence handling, no-guessing, preprocessing |
| `test_database.py` | 11 | Violation/evidence CRUD, statistics, JSON export (tmp_path isolated) |
| `test_plate_format.py` | 24 | Plate-format validation (new `ocr/plate_format.py`) |
| `test_pipeline_integration.py` | 8 | Association→violation engine end-to-end without model |
| `test_tracking.py` | 18 | Tracking result parsing, track lifecycle, TrackManager |

**Bugs found and fixed by the suite:**
1. `violation/violation_engine.py` — first-event cooldown bug: a track's FIRST violation was gated by the 10s cooldown (no violation until frame ≥ cooldown×fps). Cooldown now applies only to repeat events.
2. `association/rider_bike_association.py` — no-heads path returned bikes without association keys (KeyError downstream); now matches PlateBikeAssociation's contract.
3. `config.yaml` — duplicated `storage:` block removed.

**New module:** `ocr/plate_format.py` — validates OCR plate reads (length bounds, charset, ambiguous-char reporting). Never corrects characters (no guessing); invalid reads force `review_needed=True`. Wired into every `OCREngine.recognize()` return path.

---

## Pending Tasks

1. **Phase 8:** PySide6 GUI implementation
2. **Phase 9:** Evaluation pipeline with precision/recall metrics on annotated test set
3. **RTSP/Webcam live testing**
4. **OCR integration testing** (install paddleocr/easyocr and test --ocr flag)
5. **Create ADR documents** for key architectural decisions
6. **Scenario tests** (12 scenarios from spec section 25) and dataset-collector/evidence-capture unit tests

---

## Key Architectural Decisions

1. **Ultralytics built-in tracking** - Using `model.track()` with ByteTrack instead of custom tracker
2. **Geometric + temporal association** - IoU + center distance + containment + temporal history
3. **Ambiguity handling** - Mark uncertain associations rather than guessing
4. **Temporal confirmation** - Minimum 5 confirmed frames before violation event
5. **Feature flags** - All major components controllable via CLI flags
6. **Configuration-driven** - YAML config with section accessors
7. **Evidence traceability** - Model version, source, timestamp, track IDs in metadata