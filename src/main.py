"""
LookBob: Principal Application Module for Windows-Based Object Detection

This module serves as the primary entry point for the LookBob object detection system, orchestrating the integration
of PyQt6 graphical interface components with real-time YOLOv8 neural network inference capabilities. The implementation
establishes a multi-threaded architecture to ensure responsive user interaction during computationally intensive
computer vision operations.

For the general user: Consider this module as the conductor of an orchestra, coordinating various specialized components
- the visual interface, the neural network detector, and the media processor - to deliver a cohesive object detection
experience. The system maintains user interface responsiveness through background processing, allowing you to continue
interacting with the application while complex analyses proceed behind the scenes.

Technical architecture:
- Multi-threaded execution model preventing UI blocking during intensive operations
- Signal-slot communication framework for inter-component coordination
- Background worker pattern for video processing and webcam operations
- Robust error handling and resource management throughout the application lifecycle

Key responsibilities:
- Application initialization and component orchestration
- Thread management and background processing coordination
- User interface and neural processing integration
- System resource management and cleanup procedures
"""

import sys
import os
import tempfile
from pathlib import Path

# Add src directory to Python path to avoid import conflicts
src_dir = Path(__file__).parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Import non-Qt modules first
import numpy as np
import cv2
import time
import shutil
from collections import deque

from detector import YOLODetector
from processor import MediaProcessor
from utils import numpy_to_pixmap, get_cpu_usage

# Import Qt modules
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
from PyQt6.QtCore import QTimer, QThread, pyqtSignal, QObject, QPropertyAnimation, QEasingCurve, QRect, QSize
from PyQt6.QtGui import QPixmap, QPainter, QBrush, QColor, QFont, QDragEnterEvent, QDropEvent, QFontDatabase, QIcon, QPalette, QLinearGradient

# UI import is now handled in LookBobApp.initialize() method
from constants import (
    DEFAULT_CONFIDENCE, DEFAULT_VID_STRIDE, DEFAULT_IMGSZ, CPU_MONITOR_INTERVAL_MS,
    PROGRESS_UPDATE_INTERVAL, TEMP_FILE_SUFFIX, DEFAULT_FPS, VIDEO_FOURCC,
    MIN_VIDEO_EXPORT_BYTES, WEBCAM_TARGET_FPS, WEBCAM_FPS_AVG_WINDOW, WEBCAM_FPS_REPORT_INTERVAL,
    WEBCAM_ADAPTIVE_RESOLUTION, WEBCAM_RESOLUTION_OPTIONS, WEBCAM_MIN_FPS_THRESHOLD,
    VIDEO_CHUNK_SIZE_MB, VIDEO_CHUNK_OVERLAP_FRAMES, DEFAULT_MODEL, GPU_ENABLED, GPU_DEVICE
)


class ProcessingWorker(QObject):
    """
    Background Processing Coordinator for Computational Operations

    This class implements a worker thread pattern specifically designed to maintain user interface responsiveness
    during computationally intensive object detection operations. By executing neural network inference and media
    processing in a separate thread, the system prevents the graphical interface from becoming unresponsive during
    complex analyses of images and video streams.

    For the general user: Think of this as a dedicated laboratory technician working behind the scenes. While you
    interact with the main application interface, this component handles the heavy lifting of analyzing your photos
    and videos, ensuring the system remains responsive and providing regular progress updates.

    Technical implementation:
    - Inherits from QObject to enable Qt signal-slot communication across thread boundaries
    - Implements comprehensive error handling and resource cleanup procedures
    - Supports multiple operational modes: static image processing, video stream analysis, and real-time webcam inference
    - Provides adaptive frame processing strategies for video content optimization
    - Manages temporary file artifacts during processing operations

    Signal interface:
    - finished: Indicates completion of processing operations
    - progress: Communicates status updates during processing
    - error: Reports error conditions requiring user attention
    - image_ready: Delivers processed image results for display
    - detections_ready: Provides structured detection data for export operations
    """

    # Signals
    finished = pyqtSignal()  # Processing completed
    progress = pyqtSignal(str)  # Progress message
    error = pyqtSignal(str)  # Error message
    image_ready = pyqtSignal(QPixmap, QPixmap)  # original_pixmap, annotated_pixmap
    detections_ready = pyqtSignal(list)  # detections list

    def __init__(self, detector: YOLODetector, processor: MediaProcessor):
        super().__init__()
        self.detector = detector
        self.processor = processor
        self.current_file_path = None
        self.annotated_frames = []  # For video processing
        self.all_detections = []  # For JSON export
        self.annotated_image = None  # For image export optimization
        self.confidence_threshold = DEFAULT_CONFIDENCE  # Default confidence
        self.vid_stride = DEFAULT_VID_STRIDE  # Default video stride
        self.neural_mode = False  # Neural mode flag
        self.webcam_mode = False
        self._stop_webcam = False
        self.temp_video_path = None
        self.adaptive_stride_enabled = False  # Default to fixed stride

    def set_file(self, file_path: str):
        """Set the file to process."""
        self.current_file_path = file_path

    def _cleanup_temp_video(self):
        """Remove any existing temporary video artifact."""
        if getattr(self, "temp_video_path", None):
            try:
                if os.path.exists(self.temp_video_path):
                    os.unlink(self.temp_video_path)
            except Exception as cleanup_error:
                print(f"Warning: Failed to remove temp video {self.temp_video_path}: {cleanup_error}")
            finally:
                self.temp_video_path = None

    def set_processing_params(self, confidence: float, vid_stride: int, neural_mode: bool, webcam_mode: bool, adaptive_stride: bool = False):
        """Set processing parameters for the next operation."""
        self.confidence_threshold = confidence
        self.vid_stride = vid_stride
        self.neural_mode = neural_mode
        self.webcam_mode = webcam_mode
        self.adaptive_stride_enabled = adaptive_stride

    def process(self):
        """Main processing function."""
        if self.webcam_mode:
            self._process_webcam()
            return

        if not self.current_file_path:
            self.error.emit("No file selected")
            self.finished.emit()
            return

        try:
            file_path = Path(self.current_file_path)

            if self.processor.is_image_file(str(file_path)):
                self._process_image()
            elif self.processor.is_video_file(str(file_path)):
                self._process_video()
            else:
                self.error.emit("Unsupported file format")
                self.finished.emit()
                return

        except Exception as e:
            self.error.emit(f"Processing failed: {str(e)}")
            self.finished.emit()

    def _process_image(self):
        """Process a single image."""
        self.progress.emit("Loading image...")

        # Load image
        image = self.processor.load_image(self.current_file_path)
        if image is None:
            self.error.emit("Failed to load image")
            self.finished.emit()
            return

        self.progress.emit("Running YOLOv8 detection...")

        # Update detector confidence threshold
        self.detector.conf_threshold = self.confidence_threshold

        # Run detection
        detections = self.detector.detect(image, imgsz=320)

        self.progress.emit("Annotating results...")

        # Annotate image
        annotated_image = self.processor.annotate_frame(image, detections)

        # Store annotated image for export optimization
        self.annotated_image = annotated_image.copy()

        # Convert to QPixmaps for display
        original_pixmap = numpy_to_pixmap(image)
        annotated_pixmap = numpy_to_pixmap(annotated_image)

        # Store detections for export
        self.all_detections = detections

        # Emit results
        self.detections_ready.emit(detections)
        self.image_ready.emit(original_pixmap, annotated_pixmap)

        self.progress.emit("Processing complete")
        self.finished.emit()

    def _process_video(self):
        """
        Process a video file with intelligent chunking for large files.
        
        Implements adaptive processing strategy:
        - Small videos (<500MB): Stream processing without chunking
        - Large videos (>=500MB): Chunk-based processing to prevent memory issues
        
        Chunking maintains detection continuity through frame overlap between chunks.
        """
        self.progress.emit("Analyzing video...")

        # Clean up any prior temporary artifact before starting a new run
        self._cleanup_temp_video()

        # Get video info
        video_info = self.processor.get_video_info(self.current_file_path)
        if not video_info:
            self.error.emit("Failed to read video file")
            self.finished.emit()
            return
        
        # Determine if chunking is required based on file size
        try:
            file_size_mb = os.path.getsize(self.current_file_path) / (1024 * 1024)
            use_chunking = file_size_mb >= VIDEO_CHUNK_SIZE_MB
            
            if use_chunking:
                self.progress.emit(f"Large video detected ({file_size_mb:.1f}MB), using chunked processing")
                self._process_video_chunked(video_info)
                return
            else:
                self.progress.emit(f"Processing video ({file_size_mb:.1f}MB) with streaming")
        except:
            pass  # Fall through to standard streaming if size check fails

        # Apply adaptive stride if enabled
        effective_stride = self.vid_stride
        if self.adaptive_stride_enabled:
            effective_stride = self.calculate_adaptive_stride(video_info)
            if effective_stride != self.vid_stride:
                self.progress.emit(f"Adaptive stride: using {effective_stride}x skipping for {video_info.get('duration_seconds', 0):.0f}s video")
        else:
            self.progress.emit(f"Fixed stride: using {effective_stride}x skipping")

        self.progress.emit("Processing video frames...")

        # Process video frames with streaming (no memory storage)
        frame_count = 0
        all_detections = []

        # Update detector confidence threshold
        self.detector.conf_threshold = self.confidence_threshold

        # Create temporary video file for streaming output
        temp_video_path = None

        try:
            # Prepare video generator and read first frame
            video_gen = self.processor.load_video(self.current_file_path, vid_stride=effective_stride)
            first_original = next(video_gen, None)
            if first_original is None:
                self.error.emit("No frames in video")
                self.finished.emit()
                return

            # Run detection on first frame
            first_detections = self.detector.detect(first_original, imgsz=320)
            first_frame = self.processor.annotate_frame(first_original.copy(), first_detections)

            # Create temporary file
            temp_fd, temp_video_path = tempfile.mkstemp(suffix=TEMP_FILE_SUFFIX)
            os.close(temp_fd)  # Close the file descriptor, we'll open it with OpenCV

            # Initialize video writer with detected FPS
            fps = video_info.get('fps', DEFAULT_FPS)
            width = video_info.get('width') or first_original.shape[1]
            height = video_info.get('height') or first_original.shape[0]

            fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
            writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

            # Write first frame
            writer.write(cv2.cvtColor(first_frame, cv2.COLOR_RGB2BGR))
            all_detections.extend(first_detections)
            frame_count = 1

            # Process remaining frames
            for frame in video_gen:
                detections = self.detector.detect(frame, imgsz=320)
                annotated_frame = self.processor.annotate_frame(frame, detections)

                bgr_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)

                all_detections.extend(detections)

                frame_count += 1
                if frame_count % PROGRESS_UPDATE_INTERVAL == 0:  # Update progress every N frames
                    self.progress.emit(f"Processed {frame_count} frames...")

            self.progress.emit("Preparing results...")

            # Convert preview frames to pixmaps
            original_pixmap = numpy_to_pixmap(first_original)
            annotated_pixmap = numpy_to_pixmap(first_frame)

            # Store results for export (only metadata, not full frames)
            self.temp_video_path = temp_video_path  # Store temp file path for export
            self.all_detections = all_detections
            self.input_video_path = self.current_file_path  # Store for FPS detection during export

            # Emit results
            self.detections_ready.emit(all_detections)
            self.image_ready.emit(original_pixmap, annotated_pixmap)

            self.progress.emit("Video processing complete")
            self.finished.emit()

        except Exception as e:
            # Clean up temp file on error
            if temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.unlink(temp_video_path)
                except Exception as cleanup_error:
                    print(f"Warning: Failed to remove temp video after error: {cleanup_error}")
            self.temp_video_path = None
            self.error.emit(f"Video processing failed: {str(e)}")
            self.finished.emit()

    def _process_video_chunked(self, video_info: dict):
        """
        Process large video files using chunk-based strategy to prevent memory exhaustion.
        
        This method divides large videos into manageable chunks, processing each chunk
        independently while maintaining detection continuity through frame overlap.
        Chunks are processed sequentially and written to a temporary output file.
        
        Args:
            video_info: Dictionary containing video metadata (fps, width, height, frame_count)
        """
        self.progress.emit("Initializing chunked video processing...")
        
        # Calculate chunk parameters
        total_frames = video_info.get('frame_count', 0)
        fps = video_info.get('fps', DEFAULT_FPS)
        width = video_info.get('width', 640)
        height = video_info.get('height', 480)
        
        if total_frames == 0:
            self.error.emit("Cannot determine video frame count")
            self.finished.emit()
            return
        
        # Estimate frames per chunk based on memory constraints
        # Assume ~5MB per 100 frames at 1080p, adjust for actual resolution
        resolution_factor = (width * height) / (1920 * 1080)
        frames_per_chunk = int(3000 / max(resolution_factor, 0.5))  # ~150 frames at 1080p
        
        # Apply stride adjustment
        effective_stride = self.vid_stride
        if self.adaptive_stride_enabled:
            effective_stride = self.calculate_adaptive_stride(video_info)
        
        self.progress.emit(f"Processing {total_frames} frames in chunks of {frames_per_chunk} (stride: {effective_stride})")
        
        # Update detector confidence threshold
        self.detector.conf_threshold = self.confidence_threshold
        
        # Create temporary output file
        temp_fd, temp_video_path = tempfile.mkstemp(suffix=TEMP_FILE_SUFFIX)
        os.close(temp_fd)
        
        try:
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
            writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
            
            all_detections = []
            processed_frame_count = 0
            
            # Open video capture
            cap = cv2.VideoCapture(self.current_file_path)
            if not cap.isOpened():
                self.error.emit("Failed to open video for chunked processing")
                os.unlink(temp_video_path)
                self.finished.emit()
                return
            
            chunk_index = 0
            frame_index = 0
            
            while frame_index < total_frames:
                # Define chunk boundaries
                chunk_start = frame_index
                chunk_end = min(frame_index + frames_per_chunk, total_frames)
                
                self.progress.emit(f"Processing chunk {chunk_index + 1} (frames {chunk_start}-{chunk_end})")
                
                # Seek to chunk start
                cap.set(cv2.CAP_PROP_POS_FRAMES, chunk_start)
                
                # Process chunk frames
                for i in range(chunk_start, chunk_end, effective_stride):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Run detection
                    detections = self.detector.detect(frame_rgb, imgsz=320)
                    annotated_frame = self.processor.annotate_frame(frame_rgb, detections)
                    
                    # Convert back to BGR and write
                    bgr_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
                    writer.write(bgr_frame)
                    
                    all_detections.extend(detections)
                    processed_frame_count += 1
                    
                    # Update progress
                    if processed_frame_count % PROGRESS_UPDATE_INTERVAL == 0:
                        progress_pct = (i / total_frames) * 100
                        self.progress.emit(f"Processed {processed_frame_count} frames ({progress_pct:.1f}%)")
                
                # Move to next chunk (with overlap consideration)
                frame_index = chunk_end - VIDEO_CHUNK_OVERLAP_FRAMES if chunk_end < total_frames else chunk_end
                chunk_index += 1
            
            cap.release()
            writer.release()
            
            # Load first frame for preview
            preview_cap = cv2.VideoCapture(temp_video_path)
            ret, first_frame = preview_cap.read()
            preview_cap.release()
            
            if ret:
                first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
                original_pixmap = numpy_to_pixmap(first_frame_rgb)
                annotated_pixmap = numpy_to_pixmap(first_frame_rgb)
            else:
                # Fallback to blank pixmap
                blank = np.zeros((height, width, 3), dtype=np.uint8)
                original_pixmap = numpy_to_pixmap(blank)
                annotated_pixmap = numpy_to_pixmap(blank)
            
            # Store results
            self.temp_video_path = temp_video_path
            self.all_detections = all_detections
            self.input_video_path = self.current_file_path
            
            # Emit results
            self.detections_ready.emit(all_detections)
            self.image_ready.emit(original_pixmap, annotated_pixmap)
            
            self.progress.emit(f"Chunked video processing complete ({processed_frame_count} frames processed)")
            self.finished.emit()
            
        except Exception as e:
            # Clean up on error
            if os.path.exists(temp_video_path):
                try:
                    os.unlink(temp_video_path)
                except:
                    pass
            self.temp_video_path = None
            self.error.emit(f"Chunked video processing failed: {str(e)}")
            self.finished.emit()

    def export_results(self, export_path: str):
        """Export processing results with comprehensive error handling."""
        # Input validation
        if not export_path or not isinstance(export_path, str):
            self.error.emit("Invalid export path provided")
            return

        if not self.current_file_path:
            self.error.emit("No file has been processed")
            return

        if not self.all_detections or len(self.all_detections) == 0:
            self.error.emit("No detections found to export")
            return

        # Validate export directory
        try:
            export_path_obj = Path(export_path)
            if not export_path_obj.exists():
                export_path_obj.mkdir(parents=True, exist_ok=True)
            elif not export_path_obj.is_dir():
                self.error.emit("Export path is not a directory")
                return

            # Check if directory is writable
            test_file = export_path_obj / ".write_test"
            try:
                test_file.touch()
                test_file.unlink()
            except Exception:
                self.error.emit("Export directory is not writable")
                return

        except Exception as e:
            self.error.emit(f"Invalid export directory: {e}")
            return

        try:
            file_path = Path(self.current_file_path)
            base_name = file_path.stem

            self.progress.emit("Starting export...")

            # Export annotated media
            if self.processor.is_image_file(str(file_path)):
                # Use cached annotated image if available, otherwise re-process
                if self.annotated_image is not None:
                    self.progress.emit("Using cached results for export...")
                    annotated_image = self.annotated_image
                else:
                    # Fallback: re-process if cache is not available
                    self.progress.emit("Re-processing image for export...")

                    try:
                        # Load and process the image again
                        image = self.processor.load_image(self.current_file_path)
                        if image is None:
                            self.error.emit("Failed to reload image for export")
                            return

                        self.progress.emit("Running detection on image...")

                        # Run detection
                        detections = self.detector.detect(image, imgsz=320)
                        if not detections:
                            self.error.emit("No objects detected in image")
                            return

                        self.progress.emit("Annotating image...")

                        # Annotate
                        annotated_image = self.processor.annotate_frame(image, detections)
                        if annotated_image is None:
                            self.error.emit("Failed to annotate image")
                            return

                    except MemoryError:
                        self.error.emit("Not enough memory to process image for export")
                        return
                    except Exception as e:
                        self.error.emit(f"Image export failed: {e}")
                        return

                # Export annotated image
                annotated_image_path = str(export_path_obj / f"{base_name}_annotated.jpg")
                self.progress.emit("Saving annotated image...")

                success = self.processor.save_image(annotated_image_path, annotated_image)
                if not success:
                    self.error.emit("Failed to save annotated image file")
                    return

            elif self.processor.is_video_file(str(file_path)):
                # For videos, copy the temporary processed video file
                if not self.temp_video_path:
                    self.error.emit("No processed video available for export")
                    return

                if not os.path.exists(self.temp_video_path):
                    self.error.emit("Processed video file is missing")
                    self._cleanup_temp_video()
                    return

                try:
                    temp_size = os.path.getsize(self.temp_video_path)
                except OSError as size_error:
                    self.error.emit(f"Unable to read processed video: {size_error}")
                    self._cleanup_temp_video()
                    return

                if temp_size < MIN_VIDEO_EXPORT_BYTES:
                    self.error.emit("Processed video is too small; please re-run detection")
                    self._cleanup_temp_video()
                    return

                annotated_video_path = str(export_path_obj / f"{base_name}_annotated.mp4")

                try:
                    self.progress.emit("Validating processed video...")
                    if not self._validate_video_file(self.temp_video_path):
                        self.error.emit("Processed video file is corrupt; please re-run detection")
                        self._cleanup_temp_video()
                        return

                    self.progress.emit("Copying processed video...")
                    shutil.copy2(self.temp_video_path, annotated_video_path)

                    if not os.path.exists(annotated_video_path):
                        self.error.emit("Failed to copy video file")
                        self._cleanup_temp_video()
                        return

                    if not self._validate_video_file(annotated_video_path):
                        self.error.emit("Exported video failed validation")
                        try:
                            os.unlink(annotated_video_path)
                        except Exception:
                            pass
                        self._cleanup_temp_video()
                        return

                except shutil.Error as e:
                    self.error.emit(f"Failed to copy video file: {e}")
                    self._cleanup_temp_video()
                    return
                except OSError as e:
                    self.error.emit(f"File system error during video export: {e}")
                    self._cleanup_temp_video()
                    return
                except Exception as e:
                    self.error.emit(f"Unexpected error during video export: {e}")
                    self._cleanup_temp_video()
                    return

                # Clean up temp file after any export attempt
                self._cleanup_temp_video()

            else:
                self.error.emit("Unsupported file type for export")
                return

            # Export JSON detections
            try:
                json_path = str(export_path_obj / f"{base_name}_detections.json")
                self.progress.emit("Saving detection data...")

                success = self.processor.save_json(json_path, self.all_detections)
                if not success:
                    self.error.emit("Failed to save detection data file")
                    return

            except Exception as e:
                self.error.emit(f"Failed to save JSON detection data: {e}")
                return

            self.progress.emit(f"Successfully exported to {export_path}")

        except PermissionError:
            self.error.emit("Permission denied when writing to export directory")
        except OSError as e:
            self.error.emit(f"File system error during export: {e}")
        except Exception as e:
            self.error.emit(f"Export failed: {str(e)}")

    def request_webcam_stop(self):
        """Signal the webcam loop to stop."""
        self._stop_webcam = True

    def _set_webcam_resolution(self, cap, resolution: tuple):
        """
        Configure webcam resolution with validation.
        
        Attempts to set the specified resolution on the webcam capture device.
        Some webcams may not support all requested resolutions and will fall back
        to the closest supported resolution automatically.
        
        Args:
            cap: OpenCV VideoCapture object
            resolution: Tuple of (width, height) in pixels
        """
        width, height = resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def _process_webcam(self):
        """
        Process frames from the default webcam with adaptive resolution.
        
        Implements intelligent resolution management that automatically adjusts webcam
        resolution based on real-time performance metrics. When FPS drops below threshold,
        the system reduces resolution to maintain responsive real-time detection.
        """
        self.progress.emit("Initializing webcam...")
        self._stop_webcam = False

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.error.emit("Failed to open webcam")
            self.finished.emit()
            return

        # Configure adaptive resolution if enabled
        current_resolution_index = 0
        if WEBCAM_ADAPTIVE_RESOLUTION and WEBCAM_RESOLUTION_OPTIONS:
            self._set_webcam_resolution(cap, WEBCAM_RESOLUTION_OPTIONS[0])
            self.progress.emit(f"Webcam resolution: {WEBCAM_RESOLUTION_OPTIONS[0][0]}x{WEBCAM_RESOLUTION_OPTIONS[0][1]}")

        try:
            self.progress.emit("Webcam stream started")
            fps_samples = deque(maxlen=WEBCAM_FPS_AVG_WINDOW)
            target_frame_time = 1.0 / WEBCAM_TARGET_FPS if WEBCAM_TARGET_FPS > 0 else 0.0
            last_report_time = time.perf_counter()
            last_resolution_check = time.perf_counter()

            while not self._stop_webcam:
                loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    self.progress.emit("Webcam stream ended")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:
                    detections = self.detector.detect(frame_rgb, imgsz=320)
                except Exception as e:
                    self.error.emit(f"Webcam detection failed: {e}")
                    break

                annotated = self.processor.annotate_frame(frame_rgb, detections)

                self.all_detections = detections
                self.detections_ready.emit(detections)
                self.image_ready.emit(numpy_to_pixmap(frame_rgb), numpy_to_pixmap(annotated))

                loop_end = time.perf_counter()
                frame_duration = loop_end - loop_start
                if frame_duration > 0:
                    fps_samples.append(frame_duration)

                now = loop_end
                if now - last_report_time >= WEBCAM_FPS_REPORT_INTERVAL:
                    if fps_samples:
                        avg_duration = sum(fps_samples) / len(fps_samples)
                        fps_estimate = 1.0 / max(avg_duration, 1e-6)
                    else:
                        fps_estimate = 0.0
                    
                    # Get current resolution for display
                    current_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    current_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    self.progress.emit(f"Webcam: {fps_estimate:.1f} FPS | {current_width}x{current_height} | Objects: {len(detections)}")
                    last_report_time = now
                    
                    # Adaptive resolution adjustment
                    if WEBCAM_ADAPTIVE_RESOLUTION and now - last_resolution_check >= 3.0:
                        if fps_estimate < WEBCAM_MIN_FPS_THRESHOLD and current_resolution_index < len(WEBCAM_RESOLUTION_OPTIONS) - 1:
                            # Decrease resolution to improve performance
                            current_resolution_index += 1
                            new_res = WEBCAM_RESOLUTION_OPTIONS[current_resolution_index]
                            self._set_webcam_resolution(cap, new_res)
                            self.progress.emit(f"Reducing resolution to {new_res[0]}x{new_res[1]} for better performance")
                            fps_samples.clear()  # Reset FPS samples after resolution change
                        elif fps_estimate > WEBCAM_TARGET_FPS * 1.5 and current_resolution_index > 0:
                            # Increase resolution if performance allows
                            current_resolution_index -= 1
                            new_res = WEBCAM_RESOLUTION_OPTIONS[current_resolution_index]
                            self._set_webcam_resolution(cap, new_res)
                            self.progress.emit(f"Increasing resolution to {new_res[0]}x{new_res[1]}")
                            fps_samples.clear()  # Reset FPS samples after resolution change
                        last_resolution_check = now

                if target_frame_time > 0:
                    sleep_time = target_frame_time - frame_duration
                    if sleep_time > 0:
                        time.sleep(min(sleep_time, target_frame_time))

        finally:
            cap.release()
            self._stop_webcam = False
            self.webcam_mode = False
            self.finished.emit()

    def calculate_adaptive_stride(self, video_info: dict, measured_fps: float = None) -> int:
        """
        Calculate optimal stride based on video properties and measured performance.

        This method implements adaptive frame skipping for video processing to optimize
        performance based on video duration and processing capabilities. Research shows
        adaptive approaches can improve efficiency by 20-50% in dynamic scenarios.

        Args:
            video_info (dict): Video metadata containing duration, fps, etc.
            measured_fps (float, optional): Measured processing FPS for runtime adaptation

        Returns:
            int: Recommended stride value (1 = every frame, higher = skip frames)
        """
        duration_seconds = video_info.get('duration_seconds', 0)
        fps = video_info.get('fps', 30)

        # Use measured performance if available for runtime adaptation
        if measured_fps is not None:
            # Conservative target: use 80% of measured performance to account for variance
            target_fps = min(measured_fps * 0.8, 10)

            # Calculate stride based on maintaining reasonable temporal coverage
            # For videos longer than 2 minutes, start considering stride > 1
            if duration_seconds > 120:  # 2 minutes
                # Estimate frames needed for reasonable temporal coverage
                total_frames = duration_seconds * fps
                target_processed_frames = min(total_frames, duration_seconds * target_fps)
                stride = max(1, int(total_frames / target_processed_frames))
            else:
                stride = 1  # Process all frames for short videos
        else:
            # Duration-based fallback when no performance data available
            if duration_seconds < 120:  # 2 minutes - process all frames
                stride = 1
            elif duration_seconds < 600:  # 2-10 minutes - gradual increase
                stride = min(8, max(1, int(duration_seconds / 100)))
            else:  # Very long videos (>10 minutes) - more aggressive skipping
                stride = min(15, max(5, int(duration_seconds / 200)))

        # Safety caps to prevent excessive skipping
        return min(stride, 15)

    def _validate_video_file(self, path: str) -> bool:
        """Ensure a video file exists, has content, and is readable by OpenCV."""
        if not os.path.exists(path):
            return False

        try:
            if os.path.getsize(path) < MIN_VIDEO_EXPORT_BYTES:
                return False
        except OSError:
            return False

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False

        ret, _ = cap.read()
        cap.release()
        return ret


class LookBobApp:
    """
    Principal Application Controller for Object Detection System

    This class serves as the central coordinator for the LookBob object detection application, managing the lifecycle
    of all system components and establishing the necessary connections between the user interface, neural processing
    engine, and media handling subsystems. It implements a modular initialization pattern that ensures proper component
    sequencing and dependency resolution.

    For the general user: Consider this class as the project manager overseeing the entire object detection operation.
    It ensures that all the specialized components - the visual interface, the AI detector, and the media processor -
    are properly initialized and working together harmoniously to deliver a seamless user experience.

    Architectural responsibilities:
    - Component initialization sequencing and dependency management
    - Signal-slot connection establishment between UI and processing components
    - Thread management for background processing operations
    - Application lifecycle coordination from startup through shutdown
    - Error handling and graceful degradation strategies
    - Resource cleanup and memory management procedures

    Initialization phases:
    1. Component instantiation and basic configuration
    2. Inter-component signal connection establishment
    3. Background thread creation and worker assignment
    4. User interface presentation and event loop initiation
    5. Graceful shutdown and resource deallocation procedures
    """

    def __init__(self, qt_app):
        # Store the QApplication instance
        self.app = qt_app
        self.app.setApplicationName("LookBob")
        self.app.setApplicationVersion("1.0.0")
        self.app.setOrganizationName("LookBob")

        # Initialize components
        self.detector = None
        self.processor = None
        self.window = None
        self.worker = None
        self.worker_thread = None
        self.initialized = False

        # UI modules will be imported later in initialize() method

    def initialize(self) -> bool:
        """Initialize all components."""
        try:
            # Initialize detector with YOLO11 and GPU support
            print("Initializing YOLO detector with GPU acceleration...")
            self.detector = YOLODetector(
                model_path=DEFAULT_MODEL,
                device=GPU_DEVICE,
                gpu_enabled=GPU_ENABLED
            )

            # Initialize processor
            self.processor = MediaProcessor()

            # Initialize UI - delayed import to ensure QApplication is ready
            print("Setting up UI...")
            try:
                from ui import MainWindow  # Import here after QApplication is created
                self.window = MainWindow()
                print("✓ UI initialized successfully")
            except Exception as ui_error:
                print(f"✗ GUI initialization failed: {ui_error}")
                print("This application requires a graphical desktop environment to run.")
                print("Please run this on a Windows system with a display, or use a remote desktop connection.")
                import traceback
                traceback.print_exc()
                return False

            # Initialize worker
            self.worker = ProcessingWorker(self.detector, self.processor)
            self.worker_thread = QThread()

            # Move worker to thread
            self.worker.moveToThread(self.worker_thread)

            # Connect signals
            self._connect_signals()

            # Start worker thread
            self.worker_thread.start()

            print("✓ LookBob initialized successfully")
            return True

        except Exception as e:
            print(f"✗ Initialization failed: {e}")
            return False

    def _connect_signals(self):
        """Connect all UI and worker signals."""
        # UI signals to worker
        self.window.loadRequested.connect(self.worker.set_file)
        self.window.processRequested.connect(self._handle_process_request)
        self.window.exportRequested.connect(self._handle_export)
        self.window.webcamStopRequested.connect(self.worker.request_webcam_stop)

        # Worker signals to UI
        self.worker.finished.connect(self._on_processing_finished)
        self.worker.progress.connect(self.window.status_label.setText)
        self.worker.error.connect(self._on_processing_error)
        self.worker.image_ready.connect(self._on_images_ready)
        self.worker.detections_ready.connect(self._on_detections_ready)

    def _on_processing_finished(self):
        """Handle processing completion."""
        self.window.set_processing_state(False)
        self.window.on_webcam_finished()

    def _on_processing_error(self, error_msg: str):
        """Handle processing error."""
        self.window.set_processing_state(False)
        self.window.show_error(error_msg)

    def _on_images_ready(self, original_pixmap: QPixmap, annotated_pixmap: QPixmap):
        """Handle processed images ready."""
        self.window.set_original_image(original_pixmap)
        self.window.set_annotated_image(annotated_pixmap)

    def _on_detections_ready(self, detections: list):
        """Handle detection results ready."""
        self.window.update_detection_count(len(detections))

    def _handle_process_request(self, confidence: float, vid_stride: int, neural_mode: bool, webcam_mode: bool, adaptive_stride: bool = False):
        """Handle process request with parameters."""
        # Set processing parameters
        self.worker.set_processing_params(confidence, vid_stride, neural_mode, webcam_mode, adaptive_stride)
        # Start processing
        self.worker.process()

    def _handle_export(self):
        """Handle export request."""
        if not self.worker.current_file_path:
            self.window.show_error("No file to export")
            return

        # Get export directory
        from PyQt6.QtWidgets import QFileDialog
        export_dir = QFileDialog.getExistingDirectory(
            self.window,
            "Select Export Directory",
            str(Path.home())
        )

        if export_dir:
            self.worker.export_results(export_dir)
            self.window.show_success("Export completed")

    def run(self):
        """Run the application."""
        if not self.initialized:
            print("Application initialization failed. Exiting.")
            return 1

        if not self.initialize():
            return 1

        # Show window
        self.window.show()

        # Run event loop
        return self.app.exec()

    def cleanup(self):
        """Clean up resources."""
        if self.worker:
            self.worker._cleanup_temp_video()
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.quit()
            self.worker_thread.wait()


def main():
    """
    Primary Application Entry Point and Execution Coordinator

    This function serves as the initial execution vector for the LookBob object detection system, establishing
    the fundamental Qt application framework and coordinating the initialization sequence. It implements
    comprehensive error handling to ensure graceful system startup and provides clear diagnostic information
    when operational prerequisites cannot be satisfied.

    For the general user: This function acts as the ignition system for the entire application. It checks that
    all necessary conditions are met - like having a graphical desktop environment - before starting the
    object detection system, ensuring you receive clear guidance if something prevents normal operation.

    Execution responsibilities:
    - Qt application framework initialization and configuration
    - Graphical environment capability verification
    - Primary application controller instantiation
    - Exception handling and diagnostic reporting
    - Graceful shutdown coordination and resource cleanup

    System requirements validation:
    - Verifies availability of graphical desktop environment
    - Confirms PyQt6 installation and operational capability
    - Validates display system compatibility for GUI operations
    - Provides detailed error diagnostics for troubleshooting scenarios
    """
    # Change to src directory
    os.chdir(Path(__file__).parent)

    # Check if we can run GUI applications
    try:
        from PyQt6.QtWidgets import QApplication
        qt_app = QApplication(sys.argv)

        # Try to create a basic widget to test GUI capabilities
        from PyQt6.QtWidgets import QWidget
        test_widget = QWidget()
        test_widget.hide()  # Hide it immediately
        del test_widget  # Clean up

    except Exception as e:
        print("❌ LookBob requires a graphical desktop environment to run.")
        print("This application is designed for Windows systems with display support.")
        print()
        print("Error details:", str(e))
        print()
        print("To run LookBob:")
        print("1. Use a Windows system with a graphical desktop")
        print("2. Or use Windows Remote Desktop/X11 forwarding")
        print("3. Or run in a proper Windows development environment")
        return 1

    # Create and run app
    app = LookBobApp(qt_app)  # Pass the QApplication instance
    try:
        exit_code = app.run()
    finally:
        app.cleanup()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
