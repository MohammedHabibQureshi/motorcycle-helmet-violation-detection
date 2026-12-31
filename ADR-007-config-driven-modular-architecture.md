# ADR-007: Configuration-Driven Modular Architecture

## Status
Accepted

## Date
2026-11-22

## Context
The system has many configurable parameters (model, tracking, association, violation, OCR, evidence, dataset, storage, logging). Hardcoding values or scattering them across modules makes the system inflexible and hard to reproduce.

## Decision
Use a central YAML configuration file (`config.yaml`) with a Python settings module (`settings.py`) that provides:
- Single source of truth for all parameters
- Section accessors for type-safe config retrieval
- Hot-reload capability (for development)
- Environment-agnostic paths

### Configuration Sections
```yaml
model:          # Model path, confidence, image size, device
classes:        # Class ID → name mapping
video:          # FPS, reconnection, recording, output
tracking:       # Enabled, tracker type, buffer, thresholds
association:    # Confidence thresholds, IoU, distance
violation:      # Temporal confirmation, cooldown, max age
ocr:            # Engine, confidence, manual review
storage:        # Root paths, subdirectories
logging:        # Level, format, file/console
evidence:       # What to save, clip parameters, padding
dataset:        # Collection flags, limits
interface:      # GUI theme, preview settings
```

### Settings Module API
- `load_config(path)` - Load YAML, return dict
- `get_config()` - Get cached config
- `reload_config()` - Force reload
- `get_model_config()` - Typed accessor
- `get_video_config()` - Typed accessor
- ... (one per section)

## Consequences

### Positive
- Single file to modify for experiments
- Reproducible runs (config saved with evidence)
- Easy A/B testing (swap config files)
- Type-safe accessors prevent typos
- No code changes for parameter tuning

### Negative
- Extra abstraction layer
- Must keep config.yaml in sync with code expectations
- Runtime errors if required keys missing
- Path handling across Windows/Linux

## Alternatives Considered
1. **Environment variables** - Good for secrets, bad for complex nested config
2. **Python config module** - Harder to modify without code changes
3. **JSON config** - No comments, less readable
4. **Hardcoded constants** - Not reproducible, hard to experiment

## Implementation
- `config.yaml` - Root configuration file
- `settings.py` - Configuration loader and accessors
- All modules import from `settings` via section accessors

## Path Handling
- All paths in config use forward slashes (cross-platform)
- `Path()` constructor handles conversion
- Runtime directory created on first use

## Related
- All other ADRs (each component reads its config section)