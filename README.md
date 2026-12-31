# Helmet Violation Detection System

A modular computer vision system for detecting motorcycle riders without helmets, associating them with their vehicles, extracting license plate numbers via OCR, and saving violation evidence.

## 📌 About / Description

This project implements a complete Helmet Violation Detection pipeline using YOLO11s and computer vision techniques. It processes video streams (files, webcams, RTSP/CCTV) to detect traffic violations where motorcycle riders are not wearing helmets.

**Key capabilities:**
- **Four-class object detection** (BikeWithRider, NoHelmet, Helmet, Number_Plate) using YOLO11s
- **Multi-rider support** — tracks helmet status per rider on a single motorcycle (2/3/4-seater vehicles)
- **Temporal violation confirmation** — requires 5+ consecutive frames of NoHelmet detection to prevent false positives
- **License plate association** — links violations to motorcycle plates with re-association for low-confidence detections
- **Evidence preservation** — saves violation crops, annotated frames, and video clips with metadata
- **SQLite database** — stores violations, tracks, and evidence with automatic schema migration
- **OCR integration** — PaddleOCR/EasyOCR support for plate number extraction (optional)
- **CLI & GUI interfaces** — command-line and PySide6 graphical interface

**Topics:** `computer-vision` `yolo` `helmet-detection` `traffic-violation` `license-plate-recognition` `ocr` `pytorch` `opencv` `ultralytics` `road-safety`

---

## Architecture

### Four-Class Detection (Immutable)
| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | `BikeWithRider` | Combined motorcycle + rider bounding box |
| 1 | `NoHelmet` | Rider head without visible helmet |
| 2 | `Helmet` | Helmet detected on rider's head |
| 3 | `Number_Plate` | Motorcycle license plate |

### Multi-Rider Support
Each violation event tracks:
- `rider_count` - Total riders detected
- `no_helmet_count` - Riders without helmets
- `helmet_statuses` - List of statuses per rider (e.g., `["NoHelmet", "Helmet"]`)
- `head_boxes` - Bounding boxes for all rider heads

---

## Quick Start

### Prerequisites
- Python 3.11+
- PyTorch with CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/MohammedHabibQureshi/motorcycle-helmet-violation-detection.git
cd motorcycle-helmet-violation-detection

# Navigate to application directory
cd Code_base

# Install dependencies
pip install -r requirements.txt

# OR install directly:
pip install ultralytics>=8.0.0 opencv-python-headless tqdm
```

### Model Checkpoint Setup

The YOLO model checkpoint (`best.pt`, ~5-10 MB) is **NOT included** in this repository due to size limits.

1. **Download or obtain** the `best.pt` checkpoint (YOLO11s trained on the 4-class helmet violation dataset)
2. **Place it anywhere on your system** (e.g., `~/models/best.pt` or `./weights/best.pt`)
3. **Update `config.yaml`** with the **absolute path** to your checkpoint:

```yaml
# Code_base/config.yaml
model:
  path: "C:/Users/YourName/models/best.pt"   # Windows example
  # path: "/home/user/models/best.pt"        # Linux/macOS example
  confidence: 0.25
  image_size: 512
```

> **Where to get the model:** Train your own using the dataset/training scripts in `model_training/` (excluded from git), or contact the author for the pre-trained checkpoint.

---

## Run with Your Videos / Streams

From `Code_base/` directory:

```bash
# Basic run (file path)
python -m interface.cli --source "path/to/your/video.mp4"

# With live preview window
python -m interface.cli --source "path/to/your/video.mp4" --show

# Save annotated output video
python -m interface.cli --source "path/to/your/video.mp4" --output "path/to/output/annotated.mp4"

# With OCR enabled (requires paddleocr or easyocr installed)
python -m interface.cli --source "path/to/your/video.mp4" --ocr

# Webcam (index 0)
python -m interface.cli --source 0 --show

# RTSP stream
python -m interface.cli --source "rtsp://user:pass@ip:554/stream" --show

# Custom model checkpoint (overrides config.yaml)
python -m interface.cli --source video.mp4 --model "path/to/custom.pt"

# Adjust confidence threshold
python -m interface.cli --source video.mp4 --confidence 0.3

# Process every N frames (for speed)
python -m interface.cli --source video.mp4 --skip-frames 2
```

### CLI Options Reference

| Option | Description | Default |
|--------|-------------|---------|
| `--source` | Video file, webcam index (0), or RTSP URL | Required |
| `--show` | Show live preview window | False |
| `--output` | Save annotated video to file | None |
| `--ocr` | Enable license plate OCR | False |
| `--model` | Custom model checkpoint path | From config.yaml |
| `--confidence` | Detection confidence threshold | 0.25 |
| `--skip-frames` | Process every Nth frame (speed) | 1 |
| `--no-record` | Don't save evidence/clips | False |

---

## Running Tests

```bash
cd Code_base
python -m pytest tests/ -v
```

---

## Output

The system generates (all in `runtime_data/`, which is **git-ignored**):

1. **Database**: `runtime_data/database/violations.db` — SQLite with violations, evidence refs, track history
2. **Evidence directories**: `runtime_data/evidence/event_*/` containing:
   - `violation_crop.jpg` — cropped violation image
   - `frame_*.jpg` — annotated frames
   - `clip.mp4` — annotated video clip
3. **JSON Export**: 
   ```bash
   python -c "from storage.database import create_database; create_database().export_to_json(Path('violations_export.json'))"
   ```

---

## Project Structure

```
motorcycle-helmet-violation-detection/
├── .gitignore              # Excludes runtime data, models, databases
├── README.md               # This file
├── Code_base/              # Application source code
│   ├── interface/          # CLI & GUI (PySide6)
│   ├── detection/          # YOLO model wrapper
│   ├── video/              # Video sources (file, webcam, RTSP)
│   ├── tracking/           # Ultralytics ByteTrack
│   ├── association/        # Rider-bike, plate-bike association
│   ├── violation/          # Temporal violation engine
│   ├── storage/            # SQLite database
│   ├── ocr/                # PaddleOCR/EasyOCR wrapper
│   ├── dataset/            # Dataset collector
│   ├── tests/              # Unit tests (161 passing)
│   ├── config.yaml         # Configuration file (EDIT MODEL PATH HERE)
│   └── requirements.txt    # Python dependencies
├── model_training/         # Training assets (EXCLUDED from git)
│   └── code/HelmetViolation/
│       ├── runs/           # Training runs
│       └── datasets/       # Training datasets
└── runtime_data/           # Generated at runtime (EXCLUDED from git)
    ├── database/           # SQLite database
    ├── evidence/           # Violation crops and clips
    ├── logs/               # Application logs
    └── frames/             # Processed frames
```

---

## Development Status

| Phase | Status |
|-------|--------|
| Detection | ✅ Complete — 4-class YOLO11s |
| Tracking | ✅ Complete — Ultralytics ByteTrack |
| Association | ✅ Complete — Rider-bike & plate-bike |
| Violation Engine | ✅ Complete — Temporal confirmation |
| Database | ✅ Complete — SQLite with migration |
| OCR | ⚙️ Optional — Requires paddleocr/easyocr install |
| GUI | 📋 Planned — PySide6 (Phase 8) |

---

## Key Features in Detail

### Temporal Confirmation
- Minimum 5 consecutive frames with `NoHelmet` status
- 10-second cooldown per track between violations
- Candidate tracking with automatic cleanup

### Plate Association
- Persistent association history for temporal consistency
- Low-confidence plate detection recovery (0.26–0.35 confidence)
- Post-processing re-association after violation confirmation

### Database Schema Migration
Automatic `ALTER TABLE` migrations for existing databases when schema changes (e.g., multi-rider fields added).

---

## Privacy & Security

- ❌ Database files excluded from version control (`.gitignore`)
- ❌ Evidence crops/frames never committed to git
- ❌ No hardcoded credentials or API keys
- ❌ Source videos never modified

---

## License

MIT License

---

## Author

**MohammedHabibQureshi** — Researcher & Content Creator  
GitHub: [@MohammedHabibQureshi](https://github.com/MohammedHabibQureshi)