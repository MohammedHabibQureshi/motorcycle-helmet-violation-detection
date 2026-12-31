# ADR-003: Ultralytics Built-in ByteTrack Integration

## Status
Accepted

## Date
2026-11-22

## Context
The system needs multi-object tracking to maintain identity of motorcycles across frames for temporal association and violation confirmation.

Ultralytics YOLO provides built-in tracking support via `model.track()` with multiple tracker options (ByteTrack, BoT-SORT).

## Decision
Use Ultralytics built-in `model.track()` with ByteTrack (`bytetrack.yaml`) instead of implementing a custom tracker wrapper.

## Consequences

### Positive
- Zero external dependencies for tracking
- Consistent with Ultralytics ecosystem
- ByteTrack is well-tested and performant
- Simpler codebase (no custom tracker maintenance)
- Tracking parameters configurable via YAML
- Automatic track ID assignment to detections

### Negative
- Less control over tracking internals
- Tracker configuration via YAML file (not Python)
- Harder to inject custom association logic into tracking step
- Track management (creation/deletion) handled internally
- Limited visibility into track state (age, hits, etc.)

## Alternatives Considered
1. **Custom ByteTrack implementation** - More control, but duplicates Ultralytics effort
2. **DeepSORT** - Requires appearance features, more complex
3. **BoT-SORT** - Available in Ultralytics, but ByteTrack is faster for our use case
4. **No tracking (per-frame only)** - Loses temporal consistency, cannot confirm violations over time

## Implementation
- `tracking/tracker.py` - Thin wrapper for Ultralytics tracking
- `run_tracking_inference()` - Calls `model.track()` with config
- `parse_tracking_results()` - Extracts track IDs, boxes, classes from results
- Config via `config.yaml` tracking section

## Track Parameters (config.yaml)
```yaml
tracking:
  enabled: true
  tracker: "bytetrack.yaml"
  track_buffer: 30
  match_thresh: 0.8
```

## Related
- ADR-001: Four-Class Detection Architecture
- ADR-002: Geometric Association with Temporal Consistency