"""
OpenCV-Based Media Processing Architecture for Computer Vision Applications

This module implements comprehensive media processing capabilities utilizing OpenCV (Open Source Computer Vision),
a foundational open-source framework for computer vision and machine learning algorithms. Since its inception in 2000,
OpenCV has served as the cornerstone for computer vision applications, providing highly optimized implementations of
fundamental image processing operations.

For the general user: Consider this module as a professional media production facility equipped with state-of-the-art
post-production capabilities. The system can ingest your photographic and videographic content, apply sophisticated
analytical annotations identifying detected objects, and generate polished results suitable for dissemination or
further computational analysis.

The MediaProcessor class orchestrates the complete analytical workflow from initial media ingestion through
intelligent annotation with detection intelligence to final content archival. The architecture is specifically
engineered for seamless integration with the YOLODetector framework, establishing a cohesive end-to-end object
detection and visualization pipeline.

Core functional competencies:
- Media ingestion supporting diverse formats: images (JPG, PNG, BMP, TIFF) and video containers (MP4, AVI, MOV, MKV, WMV)
- Application of detection annotations utilizing color-coded spatial boundaries and descriptive textual overlays
- Archival of annotated content in standard media formats
- Structured JSON export of detection metadata for programmatic utilization
- Temporal optimization through selective frame processing in video sequences

Technical architecture:
- OpenCV 4.x implementation for media I/O and graphical rendering operations
- NumPy array processing paradigm for memory-efficient computational operations
- Frame subsampling algorithms for video processing optimization balancing temporal resolution and computational efficiency
- Comprehensive error management for diverse media formats and exceptional conditions

Research foundations:
- OpenCV framework: https://opencv.org/
- OpenCV technical documentation: https://docs.opencv.org/
"""

import cv2
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Generator, Optional
from pathlib import Path
from constants import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS


class MediaProcessor:
    """
    Comprehensive Media Processing Framework for Visual Content Analysis

    This class functions as the central coordination hub for all image and video processing operations within the
    LookBob ecosystem. Leveraging OpenCV's highly optimized algorithmic implementations, the processor efficiently
    manages media files while providing an intuitive, accessible interface for application integration. The architecture
    is designed to accommodate both static imagery and dynamic video streams, applying sophisticated object detection
    annotations and facilitating multi-format result exportation.

    For the general user: Consider this class as a master visual designer possessing exceptional technical proficiency.
    The system can transform your photographic and videographic content by meticulously delineating object boundaries,
    applying precise labeling, and preparing the final compositions for professional presentation or collaborative sharing.

    The framework maintains comprehensive format compatibility specifications and implements specialized methods for:
    - Media ingestion from persistent storage into computationally efficient memory representations
    - Rendering detection results as sophisticated visual overlays upon image substrates
    - Exporting processed analytical outcomes across diverse file format specifications
    - Extracting temporal and spatial metadata from video sequences for processing optimization
    """

    def __init__(self):
        """
        Initialize MediaProcessor with Comprehensive Format Compatibility Specifications

        This constructor establishes a new MediaProcessor instance configured with predefined format compatibility
        enumerations for both static imagery and dynamic video content. Upon instantiation, the system configures
        comprehensive file extension specifications for supported media types, ensuring exclusive acceptance of
        compatible formats during processing operations and providing clear diagnostic feedback regarding format
        support limitations.

        Format selections are meticulously determined based on OpenCV framework capabilities and prevalent usage patterns:
        - Static image formats: JPG (lossy compression), PNG (lossless preservation), BMP (uncompressed representation), TIFF (professional-grade specifications)
        - Dynamic video formats: MP4 (contemporary standard), AVI (legacy container), MOV (Apple ecosystem), MKV (advanced feature set), WMV (Windows platform)

        For the general user: This initialization process is analogous to establishing a specialized production studio
        equipped with precise tooling specifications. The system maintains explicit knowledge of compatible media formats
        and provides courteous guidance when encountering unsupported content types.
        """
        self.supported_image_exts = SUPPORTED_IMAGE_EXTENSIONS
        self.supported_video_exts = SUPPORTED_VIDEO_EXTENSIONS

    def is_image_file(self, file_path: str) -> bool:
        """Check if file is a supported image format."""
        return Path(file_path).suffix.lower() in self.supported_image_exts

    def is_video_file(self, file_path: str) -> bool:
        """Check if file is a supported video format."""
        return Path(file_path).suffix.lower() in self.supported_video_exts

    def load_image(self, path: str) -> Optional[np.ndarray]:
        """
        Load an image file with comprehensive validation.

        Args:
            path: Path to image file

        Returns:
            RGB numpy array or None if failed
        """
        # Input validation
        if not path or not isinstance(path, str):
            print("Error: Invalid path provided")
            return None

        file_path = Path(path)
        if not file_path.exists():
            print(f"Error: File does not exist: {path}")
            return None

        if not file_path.is_file():
            print(f"Error: Path is not a file: {path}")
            return None

        if not self.is_image_file(str(file_path)):
            print(f"Error: Unsupported image format: {file_path.suffix}")
            return None

        # Check file size (prevent loading extremely large files)
        try:
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:  # 100MB limit for images
                print(f"Error: Image file too large ({file_size_mb:.1f}MB). Maximum allowed: 100MB")
                return None
        except Exception:
            pass  # Continue if we can't check file size

        try:
            # Read image in BGR format (OpenCV default)
            image = cv2.imread(str(file_path))
            if image is None:
                print(f"Error: Failed to read image file: {path}")
                return None

            # Validate image dimensions
            height, width = image.shape[:2]
            if width == 0 or height == 0:
                print(f"Error: Invalid image dimensions: {width}x{height}")
                return None

            # Convert BGR to RGB for consistency with YOLO
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image_rgb

        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return None

    def load_video(self, path: str, vid_stride: int = 3) -> Generator[np.ndarray, None, None]:
        """
        Load a video file as a generator of RGB frames with configurable frame stride and validation.

        This method efficiently processes video files by skipping frames according to the vid_stride
        parameter. A stride of 1 processes every frame, while higher values skip frames for faster
        processing at the cost of temporal resolution.

        Args:
            path (str): Path to video file
            vid_stride (int): Frame stride - process every Nth frame (default 3 for performance)

        Yields:
            np.ndarray: RGB numpy arrays for each processed frame

        Technical details:
        - vid_stride=1: Process every frame (slowest, highest quality)
        - vid_stride=3: Process every 3rd frame (balanced performance/quality)
        - vid_stride=5: Process every 5th frame (fastest, lowest temporal resolution)
        """
        # Input validation
        if not path or not isinstance(path, str):
            print("Error: Invalid video path provided")
            return

        if not isinstance(vid_stride, int) or vid_stride < 1:
            print(f"Error: Invalid vid_stride {vid_stride}. Must be positive integer")
            return

        file_path = Path(path)
        if not file_path.exists():
            print(f"Error: Video file does not exist: {path}")
            return

        if not file_path.is_file():
            print(f"Error: Path is not a video file: {path}")
            return

        if not self.is_video_file(str(file_path)):
            print(f"Error: Unsupported video format: {file_path.suffix}")
            return

        # Check file size (prevent loading extremely large files)
        try:
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 2000:  # 2GB limit for videos
                print(f"Error: Video file too large ({file_size_mb:.1f}MB). Maximum allowed: 2000MB")
                return
        except Exception:
            pass  # Continue if we can't check file size

        cap = None
        try:
            cap = cv2.VideoCapture(str(file_path))
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {path}")

            # Validate video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if width == 0 or height == 0:
                print(f"Error: Invalid video dimensions: {width}x{height}")
                return

            if fps <= 0:
                print(f"Error: Invalid video FPS: {fps}")
                return

            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Validate frame
                if frame is None or frame.size == 0:
                    print(f"Warning: Skipping invalid frame at position {frame_count}")
                    frame_count += 1
                    continue

                # Skip frames according to vid_stride for performance
                if frame_count % vid_stride == 0:
                    try:
                        # Convert BGR to RGB
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        yield frame_rgb
                    except Exception as e:
                        print(f"Error processing frame {frame_count}: {e}")
                        frame_count += 1
                        continue

                frame_count += 1

        except Exception as e:
            print(f"Error loading video {path}: {e}")
        finally:
            if cap:
                cap.release()

    def annotate_frame(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Apply Sophisticated Visual Annotations to Image Frame Depicting Detected Object Entities

        This method accepts a pristine visual frame and superimposes informative graphical elements indicating
        objects identified through the YOLOv8 analytical framework. Each detected entity receives a colored
        rectangular boundary (emerald perimeter) accompanied by textual annotation specifying categorical
        designation and probabilistic confidence assessment.

        For the general user: Imagine presenting a photographic composition to an individual while desiring to
        emphasize particular objects of interest. Rather than verbal description alone, you delineate the
        automobile with a vivid emerald boundary and inscribe "Automobile (87% confidence)" directly upon
        the image. This approach renders the artificial intelligence discoveries immediately comprehensible.

        The annotation methodology is architected to provide:
        - Optimal visibility across diverse environmental contexts (luminous emerald boundaries, contrasting textual elements)
        - Concise yet comprehensive information presentation (categorical designation with confidence quantification)
        - Professional aesthetic suitable for dissemination or formal presentation requirements

        Args:
            frame (np.ndarray): Pristine visual content represented as NumPy matrix in RGB color space (height, width, 3).
                               This constitutes the unmodified source material requiring analytical annotation.
            detections (List[Dict]): Structured detection outcomes from YOLODetector.detect() methodology.
                                   Individual detection dictionaries must contain 'label', 'box', and 'confidence' structural elements.

        Returns:
            np.ndarray: Novel RGB matrix configuration maintaining identical dimensional parameters as input,
                       enhanced with superimposed detection annotations. Original frame remains unaltered - derivative copy returned.
                       Preserves original frame configuration when detection data absent or processing anomalies encountered.
        """
        # Input validation
        if frame is None or frame.size == 0:
            print("Error: Invalid frame provided for annotation")
            return frame

        if not isinstance(detections, list):
            print("Error: Detections must be a list")
            return frame

        # Validate frame dimensions
        if len(frame.shape) < 2:
            print("Error: Frame must have at least 2 dimensions")
            return frame

        height, width = frame.shape[:2]
        if width == 0 or height == 0:
            print(f"Error: Invalid frame dimensions: {width}x{height}")
            return frame

        # Work on a copy
        try:
            annotated = frame.copy()
        except Exception as e:
            print(f"Error creating frame copy: {e}")
            return frame

        for i, detection in enumerate(detections):
            # Validate detection structure
            if not isinstance(detection, dict):
                print(f"Warning: Detection {i} is not a dictionary, skipping")
                continue

            if 'label' not in detection or 'box' not in detection or 'confidence' not in detection:
                print(f"Warning: Detection {i} missing required keys, skipping")
                continue

            try:
                label = str(detection['label'])
                box = detection['box']
                confidence = float(detection['confidence'])

                # Validate box format
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    print(f"Warning: Detection {i} has invalid box format, skipping")
                    continue

                x, y, w, h = map(int, box)

                # Validate box coordinates
                if x < 0 or y < 0 or w <= 0 or h <= 0:
                    print(f"Warning: Detection {i} has invalid box coordinates, skipping")
                    continue

                if x + w > width or y + h > height:
                    print(f"Warning: Detection {i} box extends beyond frame boundaries, clamping")
                    x = max(0, min(x, width - w))
                    y = max(0, min(y, height - h))

                # Draw bounding box (green, thickness 2)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Prepare label text
                label_text = f"{label} {confidence:.2f}"

                # Get text size for background rectangle
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

                # Ensure label stays within frame boundaries
                label_x = max(0, min(x, width - text_w))
                label_y = max(text_h + baseline, min(y, height))

                # Draw label background (green rectangle)
                cv2.rectangle(annotated, (label_x, label_y - text_h - baseline), (label_x + text_w, label_y), (0, 255, 0), -1)

                # Draw label text (white)
                cv2.putText(annotated, label_text, (label_x, label_y - baseline),
                           font, font_scale, (255, 255, 255), thickness)

            except Exception as e:
                print(f"Error processing detection {i}: {e}")
                continue

        return annotated

    def save_image(self, path: str, frame: np.ndarray) -> bool:
        """
        Save an annotated frame as image.

        Args:
            path: Output path
            frame: RGB numpy array

        Returns:
            True if successful
        """
        try:
            # Convert RGB back to BGR for OpenCV
            if frame is not None:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                return cv2.imwrite(path, bgr_frame)
            return False

        except Exception as e:
            print(f"Error saving image {path}: {e}")
            return False

    def save_video(self, output_path: str, frames: List[np.ndarray], input_video_path: Optional[str] = None) -> bool:
        """
        Save a sequence of annotated frames as video with auto-detected FPS.

        This method creates a video file from processed frames, automatically detecting the frame rate
        from the original input video when possible. This ensures the output video maintains the same
        temporal characteristics as the source material.

        Args:
            output_path (str): Output video path (should end in .mp4)
            frames (List[np.ndarray]): List of RGB numpy arrays to save as video frames
            input_video_path (Optional[str]): Path to original input video to auto-detect FPS from.
                                           If None, defaults to 30 FPS.

        Returns:
            bool: True if video was saved successfully, False otherwise

        Technical details:
        - Uses H.264 codec (mp4v) for broad compatibility
        - Auto-detects FPS from input video when available
        - Falls back to 30 FPS if FPS detection fails
        - Converts RGB frames back to BGR for OpenCV compatibility
        """
        if not frames:
            return False

        try:
            # Get dimensions from first frame
            height, width = frames[0].shape[:2]

            # Auto-detect FPS from input video
            fps = 30  # Default fallback
            if input_video_path:
                video_info = self.get_video_info(input_video_path)
                if video_info and video_info.get('fps', 0) > 0:
                    fps = video_info['fps']
                    print(f"Auto-detected FPS: {fps}")

            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            for frame in frames:
                # Convert RGB to BGR
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)

            writer.release()
            return True

        except Exception as e:
            print(f"Error saving video {output_path}: {e}")
            return False

    def save_json(self, path: str, detections: List[Dict]) -> bool:
        """
        Save detection results as JSON.

        Args:
            path: Output JSON path
            detections: List of detection results

        Returns:
            True if successful
        """
        try:
            # Prepare JSON data
            json_data = {
                'detections': detections,
                'metadata': {
                    'total_objects': len(detections),
                    'exported_by': 'LookBob'
                }
            }

            with open(path, 'w') as f:
                json.dump(json_data, f, indent=2)

            return True

        except Exception as e:
            print(f"Error saving JSON {path}: {e}")
            return False

    def get_video_info(self, path: str) -> Optional[Dict]:
        """
        Get video file information.

        Args:
            path: Path to video file

        Returns:
            Dict with video info or None if failed
        """
        cap = None
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return None

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            return {
                'fps': fps,
                'frame_count': frame_count,
                'width': width,
                'height': height,
                'duration_seconds': frame_count / fps if fps > 0 else 0
            }

        except Exception as e:
            print(f"Error getting video info {path}: {e}")
            return None
        finally:
            if cap:
                cap.release()
