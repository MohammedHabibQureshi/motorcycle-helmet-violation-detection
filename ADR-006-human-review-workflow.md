# ADR-006: Human Review Workflow for Dataset Collection

## Status
Accepted

## Date
2026-11-22

## Context
The system collects candidate samples (crops of violations, ambiguous cases, hard examples) for future model retraining. These candidates require human review to ensure label quality before adding to training dataset.

## Decision
Implement a three-state review workflow:
- **Pending** - Newly collected, awaiting review
- **Approved** - Verified correct, ready for training export
- **Rejected** - Incorrect label, discard
- **Uncertain** - Reviewer unsure, exclude from training but keep for analysis

### Workflow
1. FrameProcessor collects candidates based on config flags
2. Each candidate saved as crop + metadata JSON
3. Metadata includes: source frame, track ID, detection boxes, model prediction, confidence
4. Human reviewer examines crops (via GUI or file browser)
5. Reviewer updates status in metadata
6. Export function filters by status for YOLO-format dataset

### Candidate Types Collected
- **Violations** - Confirmed NoHelmet events (high value)
- **Ambiguous** - Borderline associations (high value for edge cases)
- **Hard negatives** - False positives (configurable)
- **All candidates** - Everything (storage intensive, configurable)

## Consequences

### Positive
- Builds high-quality training dataset over time
- Captures real-world edge cases from deployment
- Human-in-the-loop ensures label accuracy
- Export-ready format (YOLO) for immediate retraining
- Uncertain category preserves difficult cases for analysis

### Negative
- Requires human review effort
- Storage grows with candidate collection
- Review latency before data usable for training
- No automated quality metrics for reviewer consistency

## Alternatives Considered
1. **Fully automated collection** - Risk of label noise degrading model
2. **Active learning selection** - More complex, requires uncertainty estimation
3. **No dataset collection** - Misses valuable real-world data
4. **Binary approve/reject only** - Loses nuance of uncertain cases

## Implementation
- `dataset_collector/collector.py` - DatasetCollector class
- `CandidateSample` dataclass with review_status field
- `collect_candidate()` - Saves crop + metadata
- `update_review_status()` - Updates pending → approved/rejected/uncertain
- `export_yolo_format()` - Generates YOLO dataset from approved samples

## Configuration (config.yaml)
```yaml
dataset:
  collect_all_candidates: false
  collect_violations: true
  collect_ambiguous: true
  max_samples_per_event: 3
```

## Storage Structure
```
runtime_data/
  candidate_crops/
    pending/
      candidate_{uuid}.jpg
      candidate_{uuid}.json
    approved/
      ...
    rejected/
      ...
    uncertain/
      ...
    candidates_metadata.json  # Master index
```

## Related
- ADR-005: Evidence Capture and Traceability
- Future: Phase 8 GUI for review workflow