# Helmet Violation Detection System

A modular computer vision system for detecting motorcycle riders without helmets, associating them with their vehicles, extracting license plate numbers via OCR, and saving violation evidence.

## Features

- **Multi-rider detection** with helmet status tracking per rider
- **Temporal consistency** - 5-frame minimum confirmation, 10-second cooldown per track
- **License plate association** with re-association mechanism for low-confidence plate detections
- **SQLite database** with automatic schema migration and JSON export
- **Multi-source input** - Prerecorded video, CCTV, RTSP streams, webcam
- **Evidence capture** - Violation crops, frames, and annotated video clips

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
- `helmet_statuses` - List of statuses per rider (e.g., ["NoHelmet", "Helmet"])
- `head_boxes` - Bounding boxes for all rider heads

## Quick Start

### Prerequisites
- Python 3.11+ 
- PyTorch with CUDA (optional, for GPU acceleration)

### Installation

```powershell
# Clone the repository
git clone https://github.com/MohammedHabibQureshi/Helmet_Violation.git
cd Helmet_Violation

# Navigate to application directory
cd Code_base

# Install dependencies (using requirements.txt or inline)
pip install -r requirements.txt

# OR install dependencies directly:
pip install ultralytics>=8.0.0 opencv-python-headless sqlite3 tqdm
```

### Download Model Checkpoint

The Yolo model checkpoint is too large for the repository. Download it from:

```powershell
# Create model checkpoint directory
mkdir "D:\projects\Helmet-detection\model_training\code\HelmetViolation\runs\detect\helmet_yolo11s_full_512\weights"

# Download the model checkpoint (best.pt ~5MB-10MB)
# Option 1: From Hugging Face (if available) or
# Option 2: Copy from local training output
# Option 3: From Google Drive (provide link)

# Expected path:
# D:\projects\Helmet-detection\model_training\code\HelmetViolation\runs\detect\helmet_yolo11s_full_512\weights\best.pt
```

### Configuration

Edit `config.yaml` to set your model path and parameters:

```yaml
model:
  path: "D:/projects/Helmet-detection/model_training/code/HelmetViolation/runs/detect/helmet_yolo11s_full_512/weights/best.pt"
  confidence: 0.25
  image_size: 512

violation:
  minimum_confirmed_frames: 5
  event_cooldown_seconds: 10
```

### Running the Detection

```powershell
cd Code_base

# Run on a video file (headless mode)
python -m interface.cli --source "D:\path\to\your\video.mp4" --no-record

# Run with preview window (slower)
python -m interface.cli --source "D:\path\to\your\video.mp4" --show

# Run with frame skipping for faster processing
# Processes every Nth frame (e.g., --skip-frames 3 processes 25% of frames)
python -m interface.cli --source "D:\path\to\video.mp4" --show --skip-frames 3

# Run with OCR (requires paddleocr installation)
python -m interface.cli --source "D:\path\to\video.mp4" --ocr --no-record
```

### Running Tests

```powershell
cd Code_base
python -m pytest tests/ -v
```

## Output

The system generates:

1. **Database**: `runtime_data/database/violations.db` - SQLite database with violation events, evidence references, and track history

2. **Evidence directories**: `runtime_data/evidence/event_*/` containing:
   - `violation_crop.jpg` - cropped image of the violation
   - `frame_*.jpg` - frame images
   - `clip.mp4` - annotated video clip

3. **JSON Export**: Run `python -c "from storage.database import create_database; create_database().export_to_json(Path('violations_export.json'))"` to export all data

## Project Structure

```
Helmet_Violation/
├── .gitignore              # Excludes runtime data, models, databases
├── README.md               # This file
├── CLAUDE.md               # Development notes
├── Code_base/              # Application source code
│   ├── interface/          # CLI interface
│   ├── detection/          # YOLO model wrapper
│   ├── video/              # Video sources (file, webcam, RTSP)
│   ├── tracking/           # Ultralytics ByteTrack
│   ├── association/        # Rider-bike, plate-bike association
│   ├── violation/          # Temporal violation engine
│   ├── storage/            # SQLite database
│   ├── ocr/                # PaddleOCR/EasyOCR wrapper
│   ├── dataset/            # Dataset collector
│   ├── tests/              # Unit tests
│   └── config.yaml         # Configuration file
├── model_training/         # Training assets (excluded from git)
│   └── code/HelmetViolation/
│       ├── runs/           # Training runs
│       └── datasets/       # Training datasets
└── runtime_data/           # Generated data (excluded from git)
    ├── database/           # SQLite database
    ├── evidence/           # Violation crops and clips
    ├── logs/               # Application logs
    └── frames/             # Processed frames
```

## Development Status

| Phase | Status |
|-------|--------|
| Detection | ✅ Complete - 4-class YOLO11s |
| Tracking | ✅ Complete - Ultralytics ByteTrack |
| Association | ✅ Complete - Rider-bike & plate-bike |
| Violation Engine | ✅ Complete - Temporal confirmation |
| Database | ✅ Complete - SQLite with migration |
| OCR | ⚙️ Config - Requires paddleocr installation |
| GUI | 📋 Planned - PySide6 (Phase 8) |

## Key Features in Detail

### Temporal Confirmation
- Minimum 5 consecutive frames with `NoHelmet` status
- 10-second cooldown per track between violations
- Candidate tracking with automatic cleanup

### Plate Association
- Persistent association history for temporal consistency
- Low-confidence plate detection recovery (0.26-0.35 confidence)
- Post-processing re-association after violation confirmation

### Database Schema Migration
Automatic ALTER TABLE migrations for existing databases to add new columns when schema changes.

## Privacy & Security

- Database files are excluded from version control
- Evidence crops are NOT committed to git
- No hardcoded credentials
- Source videos are never modified

## License

MIT License

## Author

MohammedHabibQureshi - Researcher & Content Creator