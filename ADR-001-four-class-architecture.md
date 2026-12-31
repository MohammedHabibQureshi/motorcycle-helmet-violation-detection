# ADR-001: Four-Class Detection Architecture

## Status
Accepted

## Date
2026-11-22

## Context
The helmet violation detection model uses a four-class architecture:
- Class 0: `BikeWithRider` (combined motorcycle + rider)
- Class 1: `NoHelmet` (exposed head)
- Class 2: `Helmet` (helmet on head)
- Class 3: `Number_Plate` (motorcycle plate)

This is a deliberate design choice that differs from typical person+vehicle separate detection approaches.

## Decision
We accept the four-class architecture as-is and build the association logic around it, rather than trying to split `BikeWithRider` into separate person and motorcycle detections.

## Consequences

### Positive
- Simpler model training (single combined class for bike+rider)
- Fewer false positives from person-vehicle misalignment
- Model already trained and validated with this architecture
- Consistent with historical training results

### Negative
- Cannot directly compute person-to-motorcycle IoU
- Must use geometric heuristics (center distance, containment, overlap)
- Head/plate association requires spatial reasoning relative to combined box
- More complex association logic needed

## Alternatives Considered
1. **Retrain with separate person/motorcycle classes** - Would require re-annotation of entire dataset, losing historical training investment
2. **Use separate person detector** - Adds computational overhead, introduces new alignment issues
3. **Post-process BikeWithRider to split** - Unreliable without keypoint/segmentation data

## Implementation Approach
- Use `BikeWithRider` bbox as anchor for all associations
- `NoHelmet`/`Helmet` association via: head above bike, horizontal alignment, containment, center distance
- `Number_Plate` association via: plate on bike rear, horizontal alignment, vertical position
- Temporal consistency via tracking IDs + history buffers
- Ambiguity states preserved rather than forcing decisions

## Related
- ADR-002: Geometric Association with Temporal Consistency
- ADR-003: Ultralytics Built-in ByteTrack Integration