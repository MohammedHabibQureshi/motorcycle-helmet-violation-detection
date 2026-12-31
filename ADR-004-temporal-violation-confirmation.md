# ADR-004: Temporal Violation Confirmation

## Status
Accepted

## Date
2026-11-22

## Context
A single-frame "NoHelmet" detection is insufficient evidence for a violation. Temporary detection errors, occlusion, and false positives require temporal confirmation before creating a violation event.

## Decision
Implement temporal confirmation with the following parameters:
- **Minimum confirmed frames:** 5 consecutive frames with violation evidence
- **Cooldown period:** 10 seconds between violation events for same track
- **Maximum track age:** 30 frames before candidate expires

### Confirmation Logic
1. Track must have `helmet_status == "NoHelmet"` for N consecutive frames
2. Association must be "confirmed" or "ambiguous" with confidence >= 0.5
3. After N frames, create violation event if cooldown passed
4. Enter cooldown for that track_id
5. Remove candidate after confirmation

### State Machine
```
NEW_CANDIDATE → CONFIRMING (frames 1..N-1) → CONFIRMED → COOLDOWN
     ↓              ↓
   EXPIRED      EXPIRED (track lost or helmet detected)
```

## Consequences

### Positive
- Eliminates single-frame false positives
- Handles temporary occlusion (track persists through gaps)
- Cooldown prevents duplicate events for same violation
- Configurable thresholds for different environments

### Negative
- Latency: violation reported N frames after first detection
- May miss very brief violations (< N frames)
- Requires tracking to maintain identity across frames
- Track ID switches can break confirmation

## Alternatives Considered
1. **Single-frame detection** - Too many false positives
2. **Probabilistic accumulation** - More complex, harder to explain
3. **Fixed time window** - Less intuitive than frame count
4. **No cooldown** - Duplicate events for same violation

## Implementation
- `violation/violation_engine.py` - ViolationEngine class
- `process_tracks()` - Main entry point per frame
- `_update_candidate()` - Track confirmation count
- `_is_confirmed()` - Check threshold
- `_check_cooldown()` - Enforce cooldown
- `_create_event()` - Generate ViolationEvent

## Configuration (config.yaml)
```yaml
violation:
  temporal_confirmation_enabled: true
  minimum_confirmed_frames: 5
  event_cooldown_seconds: 10
  max_track_age: 30
```

## Related
- ADR-002: Geometric Association with Temporal Consistency
- ADR-003: Ultralytics Built-in ByteTrack Integration