"""
Frame processing engine for Helmet Violation Detection System.
Integrates detection, tracking, association, violation detection, evidence capture, OCR, and dataset collection.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import time
from typing import Optional, Callable, List, Dict, Any, Union
import cv2
import numpy as np

from settings import get_video_config, get_logging_config, get_tracking_config
from detection.detector import Detector, Detection, create_detector_from_config
from tracking.tracker import run_tracking_inference, parse_tracking_results, parse_raw_detections, create_ultralytics_tracker
from association import (
    associate_rider_bike,
    associate_plate_bike,
    RiderBikeAssociation,
    PlateBikeAssociation
)
from violation import ViolationEngine, create_violation_engine
from evidence import EvidenceCapture, create_evidence_capture
from ocr import OCREngine, create_ocr_engine
from dataset_collector import DatasetCollector, create_dataset_collector
from storage import ViolationDatabase, create_database
from video.source import VideoSource, create_video_source
from video.recorder import VideoRecorder, EventClipRecorder, create_output_path


logger = logging.getLogger(__name__)


class FrameProcessor:
    """
    Main frame processing engine.
    Handles detection, tracking, association, violation detection, evidence capture, OCR, and dataset collection.
    """

    def __init__(
        self,
        source: VideoSource,
        detector: Optional[Detector] = None,
        show_preview: bool = False,
        record_output: bool = True,
        output_path: Optional[str] = None,
        process_every_n_frames: int = 1,
        frame_callback: Optional[Callable[[np.ndarray, List[Dict], int], None]] = None,
        violation_callback: Optional[Callable[[Any], None]] = None,
        enable_tracking: bool = True,
        enable_association: bool = True,
        enable_plate_association: bool = True,
        enable_violation_detection: bool = True,
        enable_evidence_capture: bool = True,
        enable_ocr: bool = False,
        enable_dataset_collection: bool = True
    ):
        self.source = source
        self.detector = detector or create_detector_from_config()
        self.show_preview = show_preview
        self.record_output = record_output
        self.output_path = output_path
        self.process_every_n_frames = max(1, process_every_n_frames)
        self.frame_callback = frame_callback
        self.violation_callback = violation_callback
        self.enable_tracking = enable_tracking

        # Feature flags
        self.enable_association = enable_association
        self.enable_plate_association = enable_plate_association
        self.enable_violation_detection = enable_violation_detection
        self.enable_evidence_capture = enable_evidence_capture
        self.enable_ocr = enable_ocr
        self.enable_dataset_collection = enable_dataset_collection

        self.recorder: Optional[VideoRecorder] = None
        self.event_recorder: Optional[EventClipRecorder] = None

        self.frame_count = 0
        self.processed_count = 0
        self.start_time = 0.0
        self.total_inference_time = 0.0
        self._stop_requested = False

        # Tracking
        self.tracker_config = create_ultralytics_tracker(
            get_tracking_config().get("tracker", "bytetrack.yaml")
        )

        # Persistent associators for temporal consistency
        self.rider_bike_associator = RiderBikeAssociation() if enable_association else None
        self.plate_bike_associator = PlateBikeAssociation() if enable_association and enable_plate_association else None

        # Class colors for visualization (BGR format)
        self.class_colors = {
            0: (0, 255, 0),    # BikeWithRider - Green
            1: (0, 0, 255),    # NoHelmet - Red
            2: (255, 0, 0),    # Helmet - Blue
            3: (0, 255, 255),  # Number_Plate - Yellow
        }

        self.class_names = self.detector.expected_classes

        # Initialize components
        self.violation_engine = create_violation_engine() if enable_violation_detection else None
        self.evidence_capture = create_evidence_capture() if enable_evidence_capture else None
        self.ocr_engine = create_ocr_engine() if enable_ocr else None
        self.dataset_collector = create_dataset_collector() if enable_dataset_collection else None
        self.database = create_database() if enable_violation_detection else None

        # FPS for violation engine timing
        self.fps = 25.0
        if self.violation_engine:
            self.violation_engine.set_fps(self.fps)

    def initialize_recorder(self) -> bool:
        """Initialize video recorder for annotated output."""
        if not self.record_output:
            return True

        # Determine output path
        if self.output_path:
            output_path = Path(self.output_path)
        else:
            output_path = create_output_path(
                self.source.source_id,
                self.source.__class__.__name__.replace("Source", "").lower()
            )

        # Get video properties
        props = self.source.get_properties()
        self.fps = props.get("fps", 25.0)
        width = props.get("width", 1920)
        height = props.get("height", 1080)

        # Initialize recorder
        self.recorder = VideoRecorder(
            output_path=str(output_path),
            fps=self.fps,
            frame_size=(width, height)
        )

        # Initialize event clip recorder
        evidence_root = Path("D:/projects/Helmet-detection/runtime_data/evidence")
        self.event_recorder = EventClipRecorder(
            output_dir=str(evidence_root),
            fps=self.fps,
            frame_size=(width, height)
        )

        # Update violation engine FPS
        if self.violation_engine:
            self.violation_engine.set_fps(self.fps)

        return self.recorder.start()

    def process_frame(self, frame: np.ndarray, frame_index: int) -> List[Dict[str, Any]]:
        """
        Process a single frame: run tracking inference, association, violation detection,
        evidence capture, OCR, and dataset collection.

        Args:
            frame: Input frame
            frame_index: Frame index

        Returns:
            List of processed bike tracks with associations and violation info
        """
        # Run tracking inference
        inference_start = time.time()

        if self.enable_tracking:
            # Use Ultralytics built-in tracking
            results = run_tracking_inference(
                self.detector.model,
                frame,
                tracker_config=self.tracker_config,
                imgsz=self.detector.image_size,
                conf=self.detector.confidence,
                persist=True,
                verbose=False
            )
            tracked_detections = parse_tracking_results(results, frame_index, self.class_names)

            # Also extract raw detections for Number_Plate (class 3) which may not track well due to low confidence
            # ByteTrack's new_track_thresh=0.25 filters out low-confidence plates
            raw_plate_detections = parse_raw_detections(
                results, frame_index, self.class_names, target_class_ids=[3]
            )
        else:
            # Fall back to simple detection
            detections = self.detector.detect(frame, frame_index)
            tracked_detections = [det.to_dict() for det in detections]
            raw_plate_detections = []

        inference_time = time.time() - inference_start
        self.total_inference_time += inference_time

        # Separate detections by class
        bike_tracks = [d for d in tracked_detections if d["class_id"] == 0]  # BikeWithRider
        head_detections = [d for d in tracked_detections if d["class_id"] in [1, 2]]  # NoHelmet, Helmet
        plate_detections = [d for d in tracked_detections if d["class_id"] == 3]  # Number_Plate (tracked only)

        # Also include raw (untracked) plate detections for association.
        # Raw parse returns ALL class-3 detections (with track_id when tracked),
        # so deduplicate against the tracked-only list by track_id.
        tracked_plate_ids = {d.get("track_id") for d in plate_detections if d.get("track_id") is not None}
        extra_raw_plates = [
            d for d in raw_plate_detections
            if d.get("track_id") is None or d.get("track_id") not in tracked_plate_ids
        ]
        all_plate_detections = plate_detections + extra_raw_plates

        # Rider-Bike Association
        associated_tracks = bike_tracks
        if self.enable_association and head_detections and self.rider_bike_associator:
            associated_tracks = self.rider_bike_associator.associate(associated_tracks, head_detections, frame_index)

        # Plate-Bike Association
        if self.enable_association and self.enable_plate_association and all_plate_detections and self.plate_bike_associator:
            associated_tracks = self.plate_bike_associator.associate(associated_tracks, all_plate_detections, frame_index)

        # Violation Detection
        new_violations = []
        if self.enable_violation_detection and self.violation_engine:
            new_violations = self.violation_engine.process_tracks(
                associated_tracks,
                frame_index,
                self.source.source_id,
                self.detector.model_path
            )

        # Process new violations
        for violation in new_violations:
            self._process_violation(violation, frame, frame_index, associated_tracks)
            if self.violation_callback:
                try:
                    self.violation_callback(violation)
                except Exception as e:
                    logger.error(f"Violation callback error: {e}")

        # Annotate frame if needed
        annotated_frame = frame.copy()
        if self.show_preview or self.record_output or self.event_recorder:
            annotated_frame = self.annotate_frame(annotated_frame, tracked_detections, associated_tracks, new_violations)

        # Write to output recorder
        if self.recorder and self.recorder.is_recording:
            self.recorder.write(annotated_frame)

        # Add to event recorder buffer
        if self.event_recorder:
            self.event_recorder.add_frame(annotated_frame)

        # Call custom frame callback
        if self.frame_callback:
            self.frame_callback(annotated_frame, associated_tracks, frame_index)

        # Show preview
        if self.show_preview:
            cv2.imshow(f"Helmet Detection - {self.source.source_id}", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt("User pressed 'q' to quit")

        self.processed_count += 1
        return associated_tracks

    def _post_process_plate_reassociation(
        self,
        violation: Any,
        frame: np.ndarray,
        frame_index: int,
        search_window: int = 10
    ) -> None:
        """
        Post-process re-association: search nearby frames for plate detections
        and re-associate with the violation if found.

        Args:
            violation: The confirmed violation event
            frame: Current frame
            frame_index: Current frame index
            search_window: Frames before/after to search for plate detections
        """
        if not self.plate_bike_associator:
            return

        track_id = violation.track_id
        # Search the associator's full temporal history for any plate seen on this bike
        plate_detection, confidence, status = self.plate_bike_associator.get_temporal_plate_association(
            track_id, min_frames=1
        )

        if plate_detection is not None and status in ["confirmed", "ambiguous"]:
            # We have a plate from temporal history
            violation.plate_association_status = status
            violation.plate_confidence = confidence
            violation.associated_plate = plate_detection
            violation.plate_box = plate_detection.get("bbox_xyxy")
            logger.info(f"Post-process re-associated plate for violation {violation.event_id}: status={status}, conf={confidence:.2f}")

    def _process_violation(
        self,
        violation: Any,
        frame: np.ndarray,
        frame_index: int,
        associated_tracks: List[Dict[str, Any]]
    ) -> None:
        """Process a confirmed violation event."""
        # First, try post-process plate re-association
        self._post_process_plate_reassociation(violation, frame, frame_index)

        # OCR on plate if available
        ocr_result = None
        if self.enable_ocr and self.ocr_engine:
            # First try to use plate info from violation event
            plate_box = getattr(violation, 'plate_box', None)
            if plate_box is not None:
                plate_crop = self._crop_frame(frame, plate_box)
                if plate_crop.size > 0:
                    processed_crop = self.ocr_engine.preprocess_plate(plate_crop)
                    ocr_result = self.ocr_engine.recognize(processed_crop)

                    # Update violation with OCR result
                    violation.plate_text = ocr_result.get("text")
                    violation.plate_confidence = ocr_result.get("confidence")
            else:
                # Fall back to finding track
                for track in associated_tracks:
                    if track.get("track_id") == violation.track_id:
                        plate = track.get("associated_plate")
                        if plate:
                            plate_crop = self._crop_frame(frame, plate["bbox_xyxy"])
                            if plate_crop.size > 0:
                                processed_crop = self.ocr_engine.preprocess_plate(plate_crop)
                                ocr_result = self.ocr_engine.recognize(processed_crop)

                                # Update violation with OCR result
                                violation.plate_text = ocr_result.get("text")
                                violation.plate_confidence = ocr_result.get("confidence")
                                break

        # Evidence capture
        evidence_paths = {}
        if self.enable_evidence_capture and self.evidence_capture:
            clip_buffer = self.event_recorder.get_buffer() if self.event_recorder else None
            evidence_paths = self.evidence_capture.capture_violation_evidence(
                violation.to_dict(),
                frame,
                frame_index,
                associated_tracks,
                self.fps,
                clip_buffer
            )
            violation.evidence_dir = str(Path(evidence_paths.get("metadata", "")).parent) if evidence_paths.get("metadata") else None

        # Dataset collection
        if self.enable_dataset_collection and self.dataset_collector:
            self.dataset_collector.add_candidate(
                violation.to_dict(),
                frame,
                associated_tracks,
                ocr_result
            )

        # Database storage
        if self.database:
            violation_dict = violation.to_dict()
            self.database.insert_violation(violation_dict)
            # Add evidence references (only actual file paths, not metadata fields)
            evidence_file_types = ["head_crop", "bike_crop", "plate_crop", "full_frame", "clip"]
            for evidence_type in evidence_file_types:
                file_path = evidence_paths.get(evidence_type)
                if file_path:
                    self.database.add_evidence(violation_dict["event_id"], evidence_type, file_path)

    def _crop_frame(self, frame: np.ndarray, bbox: List[float], padding: int = 10) -> np.ndarray:
        """Crop a region from frame with padding."""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]

        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        if x2 <= x1 or y2 <= y1:
            return np.array([])

        return frame[y1:y2, x1:x2].copy()

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        associated_tracks: List[Dict[str, Any]],
        violations: List[Any]
    ) -> np.ndarray:
        """Draw detection boxes, associations, and violations on frame."""
        # Draw all detections
        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
            class_id = det["class_id"]
            color = self.class_colors.get(class_id, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label with track ID if available
            track_id = det.get("track_id")
            if track_id is not None:
                label = f"{det['class_name']} ID:{track_id} {det['confidence']:.2f}"
            else:
                label = f"{det['class_name']}: {det['confidence']:.2f}"

            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                frame,
                (x1, y1 - label_size[1] - 4),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                frame,
                label,
                (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )

        # Draw association lines (bike -> heads, bike -> plate)
        for track in associated_tracks:
            bike_box = track["bbox_xyxy"]
            bike_center = (int((bike_box[0] + bike_box[2]) // 2), int((bike_box[1] + bike_box[3]) // 2))

            # Head associations — draw ALL riders (multi-rider support)
            heads = track.get("associated_heads") or []
            if not heads:
                head = track.get("associated_head")
                if head:
                    heads = [head]
            for head in heads:
                head_box = head["bbox_xyxy"]
                head_center = (int((head_box[0] + head_box[2]) // 2), int((head_box[1] + head_box[3]) // 2))
                # Green for Helmet, Red for NoHelmet
                line_color = (0, 255, 0) if head["class_id"] == 2 else (0, 0, 255)
                cv2.line(frame, bike_center, head_center, line_color, 2)

            # Draw rider count + primary helmet status
            rider_count = track.get("rider_count", len(heads))
            if rider_count > 0:
                status = track.get("helmet_status", "unknown")
                status_color = (0, 0, 255) if status == "NoHelmet" else (0, 255, 0)
                label = f"{rider_count} rider{'s' if rider_count > 1 else ''}: {status}"
                if rider_count > 1:
                    label = f"{rider_count}-SETTER: {status}"
                cv2.putText(frame, label, (bike_center[0] - 40, bike_center[1] - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            # Plate association
            plate = track.get("associated_plate")
            if plate:
                plate_box = plate["bbox_xyxy"]
                plate_center = (int((plate_box[0] + plate_box[2]) // 2), int((plate_box[1] + plate_box[3]) // 2))
                cv2.line(frame, bike_center, plate_center, (0, 255, 255), 2)

        # Draw violation alerts
        for violation in violations:
            # Find the track for this violation
            for track in associated_tracks:
                if track.get("track_id") == violation.track_id:
                    bike_box = track["bbox_xyxy"]
                    x1, y1 = map(int, (bike_box[0], bike_box[1]))
                    rider_count = getattr(violation, "rider_count", 1) or 1
                    alert = "VIOLATION!" if rider_count <= 1 else f"VIOLATION! ({rider_count}-SETTER)"
                    cv2.putText(frame, alert, (x1, y1 - 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                    cv2.rectangle(frame, (x1, y1), (int(bike_box[2]), int(bike_box[3])), (0, 0, 255), 3)
                    break

        # Draw frame info
        info = f"Frame: {self.frame_count} | Bikes: {len([t for t in associated_tracks])} | Violations: {len(violations)}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return frame

    def run(self) -> Dict[str, Any]:
        """
        Run the processing loop.

        Returns:
            Processing statistics
        """
        logger.info(f"Starting processing for source: {self.source.source_id}")

        # Open source
        if not self.source.open():
            raise RuntimeError(f"Failed to open video source: {self.source.source_id}")

        # Initialize recorder
        if self.record_output and not self.initialize_recorder():
            logger.warning("Failed to initialize recorder, continuing without recording")

        self.start_time = time.time()

        try:
            while True:
                # Check for stop request
                if self._stop_requested:
                    logger.info("Stop requested by user")
                    break

                # Read frame
                ret, frame = self.source.read()
                if not ret or frame is None:
                    logger.info("End of video stream")
                    break

                self.frame_count += 1

                # Process every N frames
                if self.frame_count % self.process_every_n_frames == 0:
                    self.process_frame(frame, self.frame_count)

                # Log progress periodically
                if self.frame_count % 100 == 0:
                    elapsed = time.time() - self.start_time
                    fps = self.frame_count / elapsed if elapsed > 0 else 0
                    logger.info(f"Processed {self.frame_count} frames ({fps:.1f} FPS)")

        except KeyboardInterrupt:
            logger.info("Processing interrupted by user")
        except Exception as e:
            logger.error(f"Processing error: {e}", exc_info=True)
            raise
        finally:
            self.cleanup()

        return self.get_statistics()

    def stop(self) -> None:
        """Request processing to stop (safe to call from another thread)."""
        self._stop_requested = True
        logger.info("Stop requested")

    def cleanup(self) -> None:
        """Clean up resources."""
        if self.recorder:
            self.recorder.stop()

        if self.event_recorder and self.event_recorder.is_recording_event():
            self.event_recorder.stop_event()

        self.source.close()

        if self.show_preview:
            cv2.destroyAllWindows()

        logger.info("Cleanup complete")

    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        elapsed = time.time() - self.start_time

        stats = {
            "source_id": self.source.source_id,
            "total_frames": self.frame_count,
            "processed_frames": self.processed_count,
            "elapsed_seconds": elapsed,
            "average_fps": self.frame_count / elapsed if elapsed > 0 else 0,
            "average_inference_fps": self.processed_count / self.total_inference_time if self.total_inference_time > 0 else 0,
            "total_inference_time": self.total_inference_time,
            "model_info": self.detector.get_model_info()
        }

        # Add violation statistics
        if self.violation_engine:
            stats["violations_detected"] = len(self.violation_engine.get_all_events())
            stats["active_candidates"] = self.violation_engine.get_candidate_count()

        # Add dataset collector statistics
        if self.dataset_collector:
            stats["dataset_stats"] = self.dataset_collector.get_statistics()

        return stats


def process_video(
    source: Union[str, int],
    output_path: Optional[str] = None,
    show_preview: bool = False,
    record_output: bool = True,
    confidence: float = 0.25,
    image_size: int = 512,
    process_every_n_frames: int = 1,
    enable_tracking: bool = True,
    enable_association: bool = True,
    enable_plate_association: bool = True,
    enable_violation_detection: bool = True,
    enable_evidence_capture: bool = True,
    enable_ocr: bool = False,
    enable_dataset_collection: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to process a video source.

    Args:
        source: Video file path, camera index, or RTSP URL
        output_path: Optional output video path
        show_preview: Show live preview window
        record_output: Save annotated output video
        confidence: Detection confidence threshold
        image_size: Inference image size
        process_every_n_frames: Process every N frames (1 = all frames)
        enable_tracking: Enable object tracking
        enable_association: Enable rider-bike and plate-bike association
        enable_plate_association: Enable plate-bike association (requires enable_association)
        enable_violation_detection: Enable violation detection
        enable_evidence_capture: Enable evidence capture
        enable_ocr: Enable OCR on plates
        enable_dataset_collection: Enable dataset collection

    Returns:
        Processing statistics
    """
    # Create video source
    video_source = create_video_source(source)

    # Create detector with custom settings
    detector = Detector(
        confidence=confidence,
        image_size=image_size
    )

    # Create and run processor
    processor = FrameProcessor(
        source=video_source,
        detector=detector,
        show_preview=show_preview,
        record_output=record_output,
        output_path=output_path,
        process_every_n_frames=process_every_n_frames,
        enable_tracking=enable_tracking,
        enable_association=enable_association,
        enable_plate_association=enable_plate_association,
        enable_violation_detection=enable_violation_detection,
        enable_evidence_capture=enable_evidence_capture,
        enable_ocr=enable_ocr,
        enable_dataset_collection=enable_dataset_collection
    )

    return processor.run()
