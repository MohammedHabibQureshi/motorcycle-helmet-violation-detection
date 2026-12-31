"""
Video recording utilities for Helmet Violation Detection System.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import Optional
import cv2
import numpy as np
from datetime import datetime

from settings import get_video_config, get_storage_config


logger = logging.getLogger(__name__)


class VideoRecorder:
    """Video recorder for saving annotated output."""

    def __init__(
        self,
        output_path: str,
        fps: float = 25.0,
        frame_size: tuple = (1920, 1080),
        codec: str = "mp4v"
    ):
        self.output_path = Path(output_path)
        self.fps = fps
        self.frame_size = frame_size  # (width, height)
        self.codec = codec

        self.writer: Optional[cv2.VideoWriter] = None
        self.is_recording = False
        self.frames_written = 0

    def start(self) -> bool:
        """Start recording."""
        try:
            # Ensure output directory exists
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                self.frame_size
            )

            if not self.writer.isOpened():
                logger.error(f"Failed to open video writer: {self.output_path}")
                return False

            self.is_recording = True
            self.frames_written = 0
            logger.info(f"Started recording to: {self.output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            return False

    def write(self, frame: np.ndarray) -> bool:
        """Write a frame to the recording."""
        if not self.is_recording or self.writer is None:
            return False

        # Resize frame if needed
        if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
            frame = cv2.resize(frame, self.frame_size)

        try:
            self.writer.write(frame)
            self.frames_written += 1
            return True
        except Exception as e:
            logger.error(f"Failed to write frame: {e}")
            return False

    def stop(self) -> None:
        """Stop recording."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.is_recording = False
        logger.info(f"Stopped recording: {self.output_path} ({self.frames_written} frames)")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class EventClipRecorder:
    """Recorder for short event clips around violations."""

    def __init__(
        self,
        output_dir: str,
        fps: float = 25.0,
        frame_size: tuple = (1920, 1080),
        codec: str = "mp4v",
        pre_event_seconds: float = 2.0,
        post_event_seconds: float = 3.0
    ):
        self.output_dir = Path(output_dir)
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec
        self.pre_event_frames = int(pre_event_seconds * fps)
        self.post_event_frames = int(post_event_seconds * fps)

        self.buffer: list = []  # Circular buffer of recent frames
        self.recording = False
        self.writer: Optional[cv2.VideoWriter] = None
        self.current_event_id: Optional[str] = None
        self.frames_after_event = 0

    def add_frame(self, frame: np.ndarray) -> None:
        """Add frame to circular buffer."""
        self.buffer.append(frame.copy())
        if len(self.buffer) > self.pre_event_frames:
            self.buffer.pop(0)

    def start_event(self, event_id: str) -> bool:
        """Start recording an event clip."""
        if self.recording:
            logger.warning(f"Already recording event {self.current_event_id}")
            return False

        self.current_event_id = event_id
        output_path = self.output_dir / f"{event_id}.mp4"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            self.fps,
            self.frame_size
        )

        if not self.writer.isOpened():
            logger.error(f"Failed to open event clip writer: {output_path}")
            return False

        # Write buffered pre-event frames
        for buffered_frame in self.buffer:
            if buffered_frame.shape[1] != self.frame_size[0] or buffered_frame.shape[0] != self.frame_size[1]:
                buffered_frame = cv2.resize(buffered_frame, self.frame_size)
            self.writer.write(buffered_frame)

        self.recording = True
        self.frames_after_event = 0
        logger.info(f"Started event clip: {event_id}")
        return True

    def write(self, frame: np.ndarray) -> bool:
        """Write frame to current event clip."""
        if not self.recording or self.writer is None:
            return False

        # Resize frame if needed
        if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
            frame = cv2.resize(frame, self.frame_size)

        try:
            self.writer.write(frame)
            self.frames_after_event += 1

            # Check if we've written enough post-event frames
            if self.frames_after_event >= self.post_event_frames:
                self.stop_event()

            return True
        except Exception as e:
            logger.error(f"Failed to write event frame: {e}")
            return False

    def stop_event(self) -> None:
        """Stop recording the current event clip."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.recording = False
        logger.info(f"Stopped event clip: {self.current_event_id} ({self.frames_after_event} post-event frames)")
        self.current_event_id = None
        self.frames_after_event = 0

    def is_recording_event(self) -> bool:
        """Check if currently recording an event."""
        return self.recording

    def get_buffer(self) -> list:
        """Get the pre-event frame buffer."""
        return self.buffer


def create_output_path(source_id: str, source_type: str, suffix: str = "annotated") -> Path:
    """Create standardized output path for recorded video."""
    storage_config = get_storage_config()
    root = Path(storage_config.get("root", "D:/projects/Helmet-detection/runtime_data"))
    recordings_dir = root / storage_config.get("recordings_subdir", "recordings")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{source_id}_{source_type}_{suffix}_{timestamp}.mp4"

    return recordings_dir / filename


def create_event_output_path(event_id: str) -> Path:
    """Create standardized output path for event clip."""
    storage_config = get_storage_config()
    root = Path(storage_config.get("root", "D:/projects/Helmet-detection/runtime_data"))
    evidence_dir = root / storage_config.get("evidence_subdir", "evidence")

    # Organize by date
    date_dir = evidence_dir / datetime.now().strftime("%Y/%m")
    date_dir.mkdir(parents=True, exist_ok=True)

    return date_dir / f"{event_id}.mp4"