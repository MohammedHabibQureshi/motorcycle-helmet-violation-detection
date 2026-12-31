"""
Detection module for Helmet Violation Detection System.
"""

from .detector import Detector, Detection, create_detector_from_config

__all__ = [
    "Detector",
    "Detection",
    "create_detector_from_config",
]