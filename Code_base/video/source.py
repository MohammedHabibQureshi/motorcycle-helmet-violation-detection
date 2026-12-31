"""
Video source abstraction for Helmet Violation Detection System.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Any, Union
import cv2
import numpy as np

from settings import get_video_config


logger = logging.getLogger(__name__)


class VideoSource(ABC):
    """Abstract base class for video sources."""

    def __init__(self, source_id: str):
        self.source_id = source_id
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_open = False
        self.frame_count = 0
        self.fps = 0.0
        self.width = 0
        self.height = 0

    @abstractmethod
    def open(self) -> bool:
        """Open the video source."""
        pass

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the source.

        Returns:
            Tuple of (success, frame) where frame is None on failure
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the video source."""
        pass

    def get_properties(self) -> dict:
        """Get video properties."""
        return {
            "source_id": self.source_id,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count
        }


class FileVideoSource(VideoSource):
    """Video file source (MP4, AVI, MOV, etc.)."""

    def __init__(self, file_path: str, source_id: Optional[str] = None):
        super().__init__(source_id or f"file_{Path(file_path).stem}")
        self.file_path = file_path
        self.config = get_video_config()

    def open(self) -> bool:
        """Open the video file."""
        logger.info(f"Opening video file: {self.file_path}")

        self.cap = cv2.VideoCapture(self.file_path)

        if not self.cap.isOpened():
            logger.error(f"Failed to open video file: {self.file_path}")
            return False

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.is_open = True
        logger.info(f"Video opened: {self.width}x{self.height} @ {self.fps:.2f} FPS, {self.frame_count} frames")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the video file."""
        if not self.is_open or self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if ret:
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            return True, frame
        else:
            logger.info("End of video file reached")
            return False, None

    def close(self) -> None:
        """Close the video file."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_open = False
        logger.info(f"Closed video file: {self.file_path}")

    def seek(self, frame_number: int) -> bool:
        """Seek to a specific frame."""
        if self.cap is not None:
            return self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        return False

    def get_current_frame(self) -> int:
        """Get current frame position."""
        if self.cap is not None:
            return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        return 0


class WebcamSource(VideoSource):
    """Webcam / USB camera source."""

    def __init__(self, camera_index: int = 0, source_id: Optional[str] = None):
        super().__init__(source_id or f"webcam_{camera_index}")
        self.camera_index = camera_index
        self.config = get_video_config()

    def open(self) -> bool:
        """Open the webcam."""
        logger.info(f"Opening webcam: {self.camera_index}")

        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            logger.error(f"Failed to open webcam: {self.camera_index}")
            return False

        # Set default FPS if configurable
        if self.config.get("default_fps"):
            self.cap.set(cv2.CAP_PROP_FPS, self.config["default_fps"])

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.is_open = True
        logger.info(f"Webcam opened: {self.width}x{self.height} @ {self.fps:.2f} FPS")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the webcam."""
        if not self.is_open or self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if ret:
            return True, frame
        else:
            logger.warning("Failed to read frame from webcam")
            return False, None

    def close(self) -> None:
        """Close the webcam."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_open = False
        logger.info(f"Closed webcam: {self.camera_index}")


class RTSPSource(VideoSource):
    """RTSP / IP camera stream source with reconnection support."""

    def __init__(
        self,
        rtsp_url: str,
        source_id: Optional[str] = None,
        reconnect_enabled: bool = True,
        reconnect_delay: int = 5,
        max_reconnect_attempts: int = 10
    ):
        super().__init__(source_id or f"rtsp_{hash(rtsp_url) % 10000}")
        self.rtsp_url = rtsp_url
        self.reconnect_enabled = reconnect_enabled
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_attempts = 0
        self.config = get_video_config()

    def open(self) -> bool:
        """Open the RTSP stream."""
        logger.info(f"Opening RTSP stream: {self.rtsp_url}")

        # Set FFMPEG options for RTSP
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)

        # Configure buffer size to reduce latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            logger.error(f"Failed to open RTSP stream: {self.rtsp_url}")
            return False

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.is_open = True
        self.reconnect_attempts = 0
        logger.info(f"RTSP stream opened: {self.width}x{self.height} @ {self.fps:.2f} FPS")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the RTSP stream with reconnection."""
        if not self.is_open or self.cap is None:
            return self._attempt_reconnect()

        ret, frame = self.cap.read()

        if ret:
            self.reconnect_attempts = 0  # Reset on successful read
            return True, frame
        else:
            logger.warning("Failed to read frame from RTSP stream")
            return self._attempt_reconnect()

    def _attempt_reconnect(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Attempt to reconnect to the RTSP stream."""
        if not self.reconnect_enabled:
            logger.error("Reconnection disabled, giving up")
            self.is_open = False
            return False, None

        if self.reconnect_attempts >= self.max_reconnect_attempts:
            logger.error(f"Max reconnection attempts ({self.max_reconnect_attempts}) reached")
            self.is_open = False
            return False, None

        self.reconnect_attempts += 1
        logger.info(f"Reconnection attempt {self.reconnect_attempts}/{self.max_reconnect_attempts}")

        import time
        time.sleep(self.reconnect_delay)

        if self.open():
            # Try reading once after reconnect
            ret, frame = self.cap.read()
            if ret:
                return True, frame

        return False, None

    def close(self) -> None:
        """Close the RTSP stream."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_open = False
        logger.info(f"Closed RTSP stream: {self.rtsp_url}")


def create_video_source(source: Union[str, int], **kwargs) -> VideoSource:
    """
    Factory function to create appropriate video source.

    Args:
        source: File path (str), camera index (int), or RTSP URL (str starting with rtsp://)
        **kwargs: Additional arguments for source configuration

    Returns:
        VideoSource instance
    """
    if isinstance(source, int):
        return WebcamSource(camera_index=source, **kwargs)

    source_str = str(source)

    if source_str.startswith("rtsp://") or source_str.startswith("rtmp://"):
        return RTSPSource(rtsp_url=source_str, **kwargs)

    # Assume file path
    return FileVideoSource(file_path=source_str, **kwargs)