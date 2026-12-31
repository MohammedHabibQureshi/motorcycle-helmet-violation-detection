# ADR-002: Geometric Association with Temporal Consistency

## Status
Accepted

## Date
2026-11-22

## Context
With the four-class architecture (BikeWithRider as combined class), we need to associate:
- Helmet/NoHelmet detections to BikeWithRider tracks
- Number_Plate detections to BikeWithRider tracks

The model does not provide separate person and motorcycle boxes, so traditional person-vehicle IoU is unavailable.

## Decision
Use a multi-factor geometric scoring system combined with temporal consistency:

### Geometric Factors (per-frame)
1. **IoU/IOA** - Intersection over Union / Intersection over Area
2. **Center Distance** - Normalized Euclidean distance between box centers
3. **Containment** - Whether head/plate center falls within bike box
4. **Vertical/Horizontal Overlap** - Alignment along axes
5. **Domain-specific constraints**:
   - Head must be above bike center (vertical)
   - Head must be horizontally aligned with bike
   - Plate must be on lower rear portion of bike

### Temporal Consistency
- Maintain history buffer (30 frames) of association scores per track
- Confirm association only after sustained high scores
- Allow "ambiguous" state when scores are borderline
- Never force a decision when uncertain

### Scoring Formula
```
association_score = w1*iou + w2*center_dist + w3*containment + w4*vertical + w5*horizontal
```
Weights tuned per association type (head-bike vs plate-bike).

## Consequences

### Positive
- Works with existing four-class model output
- Robust to temporary detection failures
- Explicit ambiguity handling prevents false associations
- Temporal smoothing reduces flickering

### Negative
- More complex than simple IoU threshold
- Requires parameter tuning (thresholds, weights, history length)
- Heuristics may not generalize to all camera angles
- No learned association - purely geometric

## Alternatives Considered
1. **Pure IoU threshold** - Too brittle, fails with partial occlusion
2. **Learned association network** - Requires training data, adds complexity
3. **Keypoint-based association** - Model doesn't provide keypoints
4. **DeepSORT-style appearance features** - Overkill, no appearance model

## Implementation
- `association/iou.py` - Basic geometric primitives
- `association/geometry.py` - Domain-specific compatibility checks
- `association/rider_bike_association.py` - Head-bike with temporal history
- `association/plate_association.py` - Plate-bike with temporal history

## Related
- ADR-001: Four-Class Detection Architecture
- ADR-003: Ultralytics Built-in ByteTrack Integration