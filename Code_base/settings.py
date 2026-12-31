"""
Configuration management for Helmet Violation Detection System.
"""

import yaml
from pathlib import Path
from typing import Any, Dict, Optional, Union
from functools import lru_cache


_CONFIG: Optional[Dict[str, Any]] = None
_CONFIG_PATH: Optional[Path] = None


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    global _CONFIG, _CONFIG_PATH

    if config_path is None:
        # Default to config.yaml in the same directory as this module
        config_path = Path(__file__).parent / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        _CONFIG = yaml.safe_load(f)

    _CONFIG_PATH = config_path
    return _CONFIG


def get_config() -> Dict[str, Any]:
    """Get the current configuration (load if not already loaded)."""
    global _CONFIG

    if _CONFIG is None:
        return load_config()

    return _CONFIG


def reload_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Reload configuration from file."""
    return load_config(config_path)


# Convenience accessors
def get_model_config() -> Dict[str, Any]:
    """Get model configuration section."""
    return get_config().get("model", {})


def get_video_config() -> Dict[str, Any]:
    """Get video configuration section."""
    return get_config().get("video", {})


def get_tracking_config() -> Dict[str, Any]:
    """Get tracking configuration section."""
    return get_config().get("tracking", {})


def get_association_config() -> Dict[str, Any]:
    """Get association configuration section."""
    return get_config().get("association", {})


def get_violation_config() -> Dict[str, Any]:
    """Get violation configuration section."""
    return get_config().get("violation", {})


def get_ocr_config() -> Dict[str, Any]:
    """Get OCR configuration section."""
    return get_config().get("ocr", {})


def get_storage_config() -> Dict[str, Any]:
    """Get storage configuration section."""
    return get_config().get("storage", {})


def get_logging_config() -> Dict[str, Any]:
    """Get logging configuration section."""
    return get_config().get("logging", {})


def get_classes() -> Dict[int, str]:
    """Get class mapping."""
    return get_config().get("classes", {})


def get_evidence_config() -> Dict[str, Any]:
    """Get evidence configuration section."""
    return get_config().get("evidence", {})


def get_dataset_config() -> Dict[str, Any]:
    """Get dataset collector configuration section."""
    return get_config().get("dataset", {})


def get_interface_config() -> Dict[str, Any]:
    """Get interface configuration section."""
    return get_config().get("interface", {})