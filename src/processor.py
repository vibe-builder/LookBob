"""
OpenCV Media Processing Pipeline for LookBob

This module provides comprehensive image and video processing capabilities using OpenCV (Open Source Computer Vision),
a powerful open-source computer vision and machine learning library. OpenCV has been a cornerstone of computer vision
applications since 2000 and provides efficient implementations of image processing algorithms.

For non-technical users: Think of this module as a professional photo and video editing studio that can:
- Load your photos and videos from disk
- Add helpful labels and boxes around objects detected by the AI
- Save the results in various formats for sharing or further use

The MediaProcessor class handles the complete pipeline from loading media files, through annotation with detection
results, to exporting the final processed content. It's designed to work seamlessly with the YOLODetector class
to provide end-to-end object detection and visualization capabilities.

Key capabilities:
- Load images (JPG, PNG, BMP, TIFF) and videos (MP4, AVI, MOV, MKV, WMV)
- Apply object detection annotations with colored bounding boxes and text labels
- Export annotated results as new image/video files
- Save detection data in JSON format for programmatic analysis
- Optimize video processing by selectively processing frames for better performance

Technical implementation:
- Uses OpenCV 4.x for image/video I/O and drawing operations
- Processes images as NumPy arrays for efficient memory handling
- Implements frame skipping for video processing to balance speed vs. accuracy
- Provides robust error handling for various media formats and edge cases

Sources:
- OpenCV: https://opencv.org/
- OpenCV documentation: https://docs.opencv.org/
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
    A comprehensive media processing engine that handles loading, annotating, and exporting visual content.

    This class serves as the central hub for all image and video operations in LookBob. It uses OpenCV's
    optimized algorithms to efficiently process media files while providing a clean, easy-to-use interface
    for the rest of the application. The processor is designed to work with both static images and video
    streams, applying object detection annotations and exporting results in multiple formats.

    For everyday users: This is like having a skilled graphic designer who can take your photos and videos,
    carefully draw boxes around important objects, add clear labels, and prepare everything for presentation
    or sharing with others.

    The class maintains lists of supported file formats and provides methods for:
    - Loading media from disk into memory-efficient formats
    - Drawing detection results as visual overlays on images
    - Exporting processed results to various file formats
    - Extracting metadata from video files for processing optimization
    """

    def __init__(self):
        """
        Initializes a new MediaProcessor instance with predefined supported file format lists.

        When you create a MediaProcessor, it sets up the lists of file extensions it can handle for both
        images and videos. This ensures that only compatible file types are accepted for processing,
        preventing errors and providing clear user feedback about format support.

        The supported formats are carefully chosen based on OpenCV's capabilities and common usage:
        - Image formats: JPG (lossy compression), PNG (lossless), BMP (uncompressed), TIFF (professional)
        - Video formats: MP4 (modern standard), AVI (legacy), MOV (Apple), MKV (advanced features), WMV (Windows)

        For non-technical users: This is like setting up a workshop with specific tools - the processor knows
        exactly which types of files it can work with and will politely let you know if you try something else.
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
        Adds visual annotations to an image frame showing the detected objects with bounding boxes and labels.

        This method takes a clean image and overlays helpful visual information about the objects detected
        by the YOLOv8 model. Each detected object gets a colored rectangle drawn around it (green border)
        and a text label showing what the object is and how confident the AI is in its identification.

        For non-technical users: Imagine you're showing someone a photo and you want to point out specific
        objects. Instead of just saying "Look at that car," you draw a bright green box around the car and
        write "Car (87% confident)" right on the image. This makes it immediately clear what the AI found.

        The annotation style is designed to be:
        - Clearly visible against various backgrounds (bright green boxes, white text on colored background)
        - Informative but not overwhelming (object name + confidence percentage)
        - Professional looking for sharing or presentation purposes

        Args:
            frame (np.ndarray): The original image as a NumPy array in RGB format (height, width, 3).
                               This should be the unmodified image you want to annotate.
            detections (List[Dict]): List of detection results from the YOLODetector.detect() method.
                                   Each detection dictionary should contain 'label', 'box', and 'confidence' keys.

        Returns:
            np.ndarray: A new RGB image array with the same dimensions as the input, but with detection
                       annotations drawn on top. The original frame is not modified - a copy is returned.
                       Returns the original frame unchanged if no detections are provided or if there's an error.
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
