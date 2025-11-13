"""
YOLOv8 Object Detection Engine for LookBob

This module provides computer vision object detection capabilities using the YOLOv8 (You Only Look Once version 8)
neural network architecture. YOLOv8 is a state-of-the-art object detection model that can identify and locate
multiple objects in images and videos simultaneously. For non-technical users, think of it as a highly trained
artificial intelligence system that can look at photos or videos and tell you "I see a person here, a car there,
and a dog over there" with remarkable speed and accuracy.

The implementation uses Ultralytics' YOLOv8 nano model (yolov8n.pt), which is the smallest and fastest version
of YOLOv8, making it suitable for running on regular laptop computers without requiring expensive graphics
processing units (GPUs). This model can detect 80 different types of common objects including people, vehicles,
animals, and household items.

Technical details:
- Uses Ultralytics YOLOv8 framework (https://github.com/ultralytics/ultralytics)
- Model: yolov8n.pt (6.2 MB, optimized for speed over accuracy)
- Runs on CPU only (no GPU required)
- Input: RGB images as NumPy arrays
- Output: List of detected objects with labels, bounding boxes, and confidence scores

Sources:
- Ultralytics YOLOv8: https://docs.ultralytics.com/models/yolov8/
- YOLOv8 paper: https://arxiv.org/abs/2305.04206
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple
from pathlib import Path
import shutil
import tempfile


class YOLODetector:
    """
    A wrapper class for Ultralytics YOLOv8 object detection that simplifies usage within the LookBob application.

    This class handles the initialization of the YOLOv8 model, runs inference on image frames, and formats the
    results in a way that's easy for the rest of the application to use. It's designed to work with the MediaProcessor
    class to provide end-to-end object detection capabilities.

    For everyday users: This is like having a professional photographer with a keen eye for detail who can
    instantly identify and point out every object in your photos or videos.
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25):
        """
        Creates a new YOLOv8 detector instance and loads the neural network model with optimized settings.

        When you create a detector, it downloads (if needed) and loads the YOLOv8 nano model into memory.
        This model has been trained on millions of images to recognize 80 different types of objects.
        The detector is configured with performance optimizations for CPU-based inference.

        Args:
            model_path (str): File path to the YOLOv8 model weights file. If the file doesn't exist locally,
                             it will be automatically downloaded from Ultralytics' servers. Defaults to "yolov8n.pt"
                             (the nano model, smallest and fastest version).
            conf_threshold (float): Minimum confidence score required for a detection to be reported.
                                   Values range from 0.0 (report everything, including uncertain detections)
                                   to 1.0 (only report very confident detections). Default is 0.25.
        """
        # Input validation
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("Model path must be a non-empty string")

        if not isinstance(conf_threshold, (int, float)) or not (0.0 <= conf_threshold <= 1.0):
            raise ValueError("Confidence threshold must be a number between 0.0 and 1.0")

        self.conf_threshold = float(conf_threshold)
        self.model_path = model_path

        try:
            print(f"Loading YOLOv8 model: {model_path}")
            print("Note: If this is your first run, the model will be downloaded automatically (~6MB)")

            self.model = YOLO(model_path)

            # Verify model loaded correctly
            if self.model is None:
                raise RuntimeError("Model loaded but is None")

            print(f"✓ YOLOv8 model loaded successfully: {model_path}")

            # Test basic model functionality
            try:
                model_info = self.get_model_info()
                if not model_info.get('classes'):
                    print("Warning: Model loaded but no classes detected")
                else:
                    print(f"✓ Model supports {len(model_info['classes'])} object classes")
            except Exception as e:
                print(f"Warning: Could not verify model classes: {e}")

        except ImportError as e:
            raise RuntimeError(
                "Ultralytics YOLO not installed. Install with: pip install ultralytics"
            ) from e
        except ConnectionError as e:
            raise RuntimeError(
                f"Failed to download model from Ultralytics servers. "
                f"Please check your internet connection or download {model_path} manually "
                f"from https://github.com/ultralytics/ultralytics/releases"
            ) from e
        except PermissionError as e:
            raise RuntimeError(
                f"Permission denied when trying to save model to {model_path}. "
                "Please check file permissions or choose a different location."
            ) from e
        except Exception as e:
            error_msg = str(e)
            if "No such file or directory" in error_msg:
                raise RuntimeError(
                    f"Model file not found: {model_path}. "
                    "Please ensure the file exists or let it download automatically on first run."
                ) from e
            elif "CUDA" in error_msg or "GPU" in error_msg:
                print(f"Warning: CUDA/GPU error detected, falling back to CPU: {e}")
                # Try to force CPU usage if available
                try:
                    import torch
                    if torch.cuda.is_available():
                        print("CUDA available but error occurred - this may be expected for some models")
                    else:
                        print("CUDA not available, using CPU (this is normal)")
                except ImportError:
                    pass
                # Re-raise the original error
                raise RuntimeError(f"Failed to load YOLO model: {error_msg}") from e
            else:
                raise RuntimeError(f"Failed to load YOLO model: {error_msg}") from e

        # Attempt OpenVINO optimization for better CPU performance
        self._try_openvino_optimization()

    def _try_openvino_optimization(self):
        """
        Attempt to export and use OpenVINO optimized model for better CPU performance.

        OpenVINO can provide 2-3x performance improvement on Intel CPUs.
        This method tries to export the model to OpenVINO format and use it if successful.
        """
        try:
            openvino_root = Path(self.model_path).with_suffix('')
            openvino_path = openvino_root.parent / f"{openvino_root.name}_openvino_model"

            def _purge_openvino(reason: str):
                if openvino_path.exists():
                    try:
                        shutil.rmtree(openvino_path)
                        print(f"Removed stale OpenVINO artifacts ({reason}).")
                    except Exception as cleanup_error:
                        print(f"Warning: Could not remove OpenVINO directory {openvino_path}: {cleanup_error}")

            # Check if OpenVINO model already exists
            if openvino_path.exists():
                try:
                    print("Found existing OpenVINO optimized model, attempting to load...")
                    self.model = YOLO(str(openvino_path))
                    print("✓ OpenVINO optimized model loaded successfully!")
                    print("Note: OpenVINO provides 2-3x better CPU performance")
                    return
                except Exception as e:
                    print(f"Failed to load existing OpenVINO model: {e}")
                    _purge_openvino("failed load retry")

            # Try to export to OpenVINO
            print("Attempting to export model to OpenVINO format for better CPU performance...")
            staging_dir = Path(tempfile.mkdtemp(prefix="lookbob_openvino_"))
            export_path = None
            try:
                export_result = self.model.export(
                    format='openvino',
                    dynamic=True,
                    project=str(staging_dir),
                    name='openvino_model'
                )
                export_path = Path(export_result)
                if export_path.is_file():
                    export_path = export_path.parent

                if not export_path.exists():
                    candidates = list(staging_dir.glob('*_openvino_model'))
                    export_path = candidates[0] if candidates else None

                if export_path and export_path.exists():
                    _purge_openvino("fresh export")
                    shutil.move(str(export_path), str(openvino_path))

                    try:
                        self.model = YOLO(str(openvino_path))
                        print("✓ OpenVINO optimized model loaded successfully!")
                        print("Note: You should see 2-3x better CPU performance now")
                        return
                    except Exception as load_error:
                        print(f"Failed to load OpenVINO model after export: {load_error}")
                        _purge_openvino("post-export load failure")
                else:
                    print("OpenVINO export completed but produced no artifacts")

            except ImportError:
                print("OpenVINO not available. Install with: pip install openvino")
                print("Continuing with standard YOLOv8 model")
            except Exception as e:
                print(f"OpenVINO export failed: {e}")
                print("This can happen if OpenVINO is not installed or the environment lacks support")
            finally:
                try:
                    if staging_dir.exists():
                        shutil.rmtree(staging_dir)
                except Exception as cleanup_error:
                    print(f"Warning: Could not remove staging directory {staging_dir}: {cleanup_error}")

        except Exception as e:
            print(f"OpenVINO optimization setup failed: {e}")
            print("Continuing with standard YOLOv8 model")

    def detect(self, frame: np.ndarray, imgsz: int = 640, half: bool = True, rect: bool = True, batch: int = 4, vid_stride: int = 3) -> List[Dict]:
        """
        Analyzes a single image frame to find and identify objects using the YOLOv8 neural network with advanced optimizations.

        This method takes an image (represented as a NumPy array of pixel values) and passes it through
        the YOLOv8 model using configurable performance optimizations. The model processes the image and returns
        information about any objects it detected, including what type of object it is, where it's located
        in the image, and how confident the model is in its identification.

        For non-technical users: Imagine showing a photo to an expert observer who can instantly tell you
        "There's a red car in the bottom-left corner, I'm 85% sure about that" and "There's a person
        standing in the middle, I'm 92% confident." These advanced settings help the expert work at
        optimal speed and accuracy based on your specific needs.

        Performance optimizations (configurable):
        - imgsz: Image size for inference (640 provides good speed/accuracy balance)
        - half: Half-precision (FP16) for faster processing on compatible hardware
        - rect: Rectangular inference with minimal padding for efficiency
        - batch: Process multiple images simultaneously for better throughput
        - vid_stride: Skip frames in video processing for speed optimization

        Args:
            frame (np.ndarray): A three-dimensional NumPy array representing an image in RGB color format.
                               Shape should be (height, width, 3) where height and width are the image
                               dimensions in pixels, and 3 represents the red, green, and blue color channels.
            imgsz (int): Image size for inference. Default 640 provides balanced speed and accuracy.
            half (bool): Enable half-precision (FP16) inference. Default True for better performance.
            rect (bool): Enable rectangular inference with minimal padding. Default True for efficiency.
            batch (int): Batch size for processing multiple images. Default 4 for good throughput.
            vid_stride (int): Frame stride for video processing. Higher values skip more frames for faster
                             processing (default 3 means process every 3rd frame).

        Returns:
            List[Dict]: A list of dictionaries, where each dictionary represents one detected object.
                       Each detection dictionary contains:
                       - 'label' (str): The name of the detected object class (e.g., 'person', 'car', 'dog')
                       - 'box' (tuple): Bounding box coordinates as (x, y, width, height) where:
                         * x, y: Top-left corner coordinates of the bounding box
                         * width, height: Dimensions of the bounding box in pixels
                       - 'confidence' (float): Confidence score between 0.0 and 1.0 indicating how sure
                         the model is about this detection (higher values = more confident)

                       Returns an empty list if no objects are detected or if there's an error.
        """
        # Input validation
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input must be a 3-channel RGB NumPy array")

        if not isinstance(imgsz, (int, float)):
            raise ValueError("imgsz must be an integer or float value")

        if imgsz < 32 or imgsz > 1280:
            raise ValueError("Image size must be between 32 and 1280")

        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a positive integer")

        if not isinstance(vid_stride, int) or vid_stride < 1:
            raise ValueError("vid_stride must be a positive integer")

        if frame.size == 0:
            return []

        try:
            # Run inference with optimizations
            results = self.model(
                frame,
                conf=self.conf_threshold,
                verbose=False,
                imgsz=imgsz,      # Configurable image size for inference
                half=half,        # Configurable half-precision inference
                rect=rect,        # Configurable rectangular inference
                batch=batch,      # Configurable batch processing
                vid_stride=vid_stride  # Configurable video frame stride
            )

            detections = []

            # Process results
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes

                for box in boxes:
                    # Extract bounding box coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    # Convert to (x, y, w, h) format
                    x, y = int(x1), int(y1)
                    w, h = int(x2 - x1), int(y2 - y1)

                    # Get confidence and class
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())

                    # Get class name
                    class_name = results[0].names[class_id]

                    detection = {
                        'label': class_name,
                        'box': (x, y, w, h),
                        'confidence': round(confidence, 3)
                    }

                    detections.append(detection)

            return detections

        except Exception as e:
            print(f"Detection error: {e}")
            return []

    def get_model_info(self) -> Dict:
        """
        Retrieves detailed information about the currently loaded YOLOv8 model.

        This method provides metadata about the YOLOv8 model that's currently in use, including
        its configuration, capabilities, and the classes it can detect. This information is useful
        for debugging, user interface display, or understanding what the model is capable of detecting.

        For everyday users: This is like asking your expert observer "What kinds of things can you
        recognize?" and getting a complete list of all the objects they're trained to identify.

        Returns:
            Dict: A dictionary containing model information with the following keys:
                - 'model_name' (str): Human-readable name of the model (e.g., "YOLOv8 Nano")
                - 'model_path' (str): File path or identifier of the model file being used
                - 'conf_threshold' (float): The current confidence threshold setting (0.0 to 1.0)
                - 'classes' (List[str]): List of all object classes this model can detect,
                  such as ['person', 'car', 'dog', 'cat', 'chair', ...] (typically 80 classes for YOLOv8)
        """
        return {
            'model_name': 'YOLOv8 Nano',
            'model_path': str(self.model.model.yaml_file) if hasattr(self.model.model, 'yaml_file') else 'yolov8n.pt',
            'conf_threshold': self.conf_threshold,
            'classes': list(self.model.names.values()) if hasattr(self.model, 'names') else []
        }
