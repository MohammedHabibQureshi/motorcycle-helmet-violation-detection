# ADR-005: Evidence Capture and Traceability

## Status
Accepted

## Date
2026-11-22

## Context
Each violation event must be backed by verifiable evidence for legal/administrative review and for research evaluation. Evidence must be traceable to the exact model, source, frame, and detection that triggered it.

## Decision
Capture multiple evidence types per violation with rich metadata:

### Evidence Types
1. **Head crop** - NoHelmet/Helmet detection crop (with padding)
2. **Bike crop** - BikeWithRider detection crop
3. **Plate crop** - Number_Plate detection crop (if associated)
4. **Full frame** - Complete annotated frame at violation moment
5. **Video clip** - Pre/post frames around violation (circular buffer)

### Metadata (JSON per event)
```json
{
  "event": { ... violation event fields ... },
  "evidence_paths": { "head_crop": "...", "bike_crop": "...", ... },
  "capture_time": "ISO timestamp",
  "model_checkpoint": "full path to .pt file",
  "source_id": "video/webcam/rtsp identifier",
  "frame_index": 1850
}
```

### Storage Structure
```
runtime_data/
  evidence/
    event_{event_id}_{timestamp}/
      head_{event_id}.jpg
      bike_{event_id}.jpg
      plate_{event_id}.jpg (optional)
      frame_{event_id}.jpg
      clip_{event_id}.mp4
      metadata_{event_id}.json
```

## Consequences

### Positive
- Complete audit trail for each violation
- Multiple evidence types support different review needs
- Video clip provides context (before/after)
- Model checkpoint recorded for reproducibility
- Standardized format enables automated processing

### Negative
- Storage growth (mitigated by config flags)
- Video clips consume significant space
- Must manage cleanup/retention policies

## Alternatives Considered
1. **Single annotated frame only** - Insufficient for review
2. **Database BLOB storage** - Bloats DB, harder to access
3. **Cloud upload** - Adds infrastructure complexity
4. **No video clips** - Loses temporal context

## Implementation
- `evidence/capture.py` - EvidenceCapture class
- `capture_evidence()` - Main method, saves all types
- `EventClipRecorder` - Circular buffer for video clips
- Configurable via `config.yaml` evidence section

## Configuration (config.yaml)
```yaml
evidence:
  save_head_crop: true
  save_bike_crop: true
  save_plate_crop: true
  save_full_frame: true
  save_clip: true
  clip_pre_frames: 30
  clip_post_frames: 30
  clip_fps: 25
  crop_padding: 10
```

## Related
- ADR-004: Temporal Violation Confirmation
- ADR-006: Human Review Workflow for Dataset Collection