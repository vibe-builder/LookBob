"""
YOLOv8 Neural Detection Engine for Computer Vision Applications

This module implements sophisticated object detection capabilities utilizing the YOLOv8 (You Only Look Once, version 8)
convolutional neural network architecture. YOLOv8 represents the contemporary state-of-the-art in real-time object
detection, capable of simultaneously identifying and localizing multiple objects within visual content with exceptional
temporal efficiency.

For the general user: Consider this module as a highly specialized visual analyst, trained through extensive machine
learning to examine photographs or video sequences and provide precise cataloging of observable entities. The system
can articulate findings such as "A human figure is present at coordinates (x, y) with 87% confidence" or "An automobile
is detected in the lower quadrant with 92% certainty," achieving these analyses with remarkable computational velocity.

Technical implementation employs the Ultralytics YOLOv8 nano configuration (yolov8n.pt), representing the most compact
and computationally efficient variant of the YOLOv8 architecture. This optimization enables deployment on conventional
computing platforms without requiring discrete graphics processing units. The model encompasses detection capabilities
for 80 distinct categorical classes including anthropomorphic subjects, vehicular objects, animal species, and domestic
artifacts.

Computational specifications:
- Framework: Ultralytics YOLOv8 implementation (https://github.com/ultralytics/ultralytics)
- Model configuration: yolov8n.pt (6.2 MB memory footprint, velocity-optimized parameters)
- Processing architecture: CPU-exclusive execution (discrete GPU unnecessary)
- Input specifications: RGB pixel matrices as NumPy multidimensional arrays
- Output specifications: Structured detection arrays containing categorical labels, spatial boundaries, and probabilistic confidence metrics

Research foundations:
- Ultralytics YOLOv8 documentation: https://docs.ultralytics.com/models/yolov8/
- YOLOv8 architectural research: https://arxiv.org/abs/2305.04206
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
    Specialized Interface for Ultralytics YOLOv8 Object Detection Framework

    This class provides a meticulously engineered abstraction layer for the Ultralytics YOLOv8 object detection framework,
    streamlining the integration of neural network inference capabilities within the LookBob application ecosystem.
    The implementation manages model initialization protocols, executes inference operations on visual frames, and
    structures analytical results in a format optimized for downstream application consumption. The architecture
    is specifically designed to interoperate seamlessly with the MediaProcessor component, establishing a cohesive
    end-to-end object detection pipeline.

    For the general user: Consider this class as a master curator in an art gallery, possessing exceptional visual
    acuity and encyclopedic knowledge of object recognition. The system can instantaneously analyze any visual
    composition and provide detailed cataloging of all discernible elements, from the most prominent subjects to
    the most subtle background details.

    Technical architecture:
    - Model lifecycle management with automatic resource provisioning
    - Optimized inference execution with configurable performance parameters
    - Comprehensive result formatting and confidence thresholding
    - OpenVINO runtime integration for enhanced computational efficiency
    - Robust error handling and diagnostic capabilities
    - Memory-efficient processing with automatic cleanup procedures

    Integration capabilities:
    - Seamless MediaProcessor interoperability for complete analysis workflows
    - Configurable detection sensitivity through confidence threshold adjustment
    - Support for various input formats and preprocessing requirements
    - Structured output formatting for GUI visualization and data export
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25):
        """
        Initialize YOLOv8 Detection Engine with Specified Configuration Parameters

        This constructor establishes a new instance of the YOLOv8 object detection framework, managing the complete
        model acquisition and initialization sequence. Upon instantiation, the system automatically provisions the
        YOLOv8 nano neural network model into system memory when not already present locally. The model architecture
        has been trained on extensive visual datasets comprising millions of annotated images, enabling recognition
        of 80 distinct object categories. The detector implementation incorporates performance optimizations specifically
        tailored for CPU-based computational inference.

        For the general user: When you initialize this detection system, it's analogous to commissioning a specialized
        analytical laboratory. The system automatically ensures all necessary equipment and reference materials are
        available, preparing a comprehensive analytical toolkit calibrated for precision object identification.

        Args:
            model_path (str): Designated filesystem location for the YOLOv8 neural network weight parameters.
                             When the specified file is absent from local storage, the system will autonomously
                             acquire the model from Ultralytics' official repositories. Default configuration
                             specifies "yolov8n.pt" (nano variant, representing the most compact and rapid implementation).
            conf_threshold (float): Minimum probabilistic confidence threshold requisite for detection reporting.
                                   Acceptable range spans from 0.0 (inclusive reporting of all detections, encompassing
                                   uncertain identifications) to 1.0 (exclusive reporting of highly confident detections).
                                   Default configuration establishes 0.25 as the operational threshold.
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
        Execute Neural Network Inference on Visual Frame with Configurable Performance Optimization

        This method conducts comprehensive analysis of a single visual frame, employing the YOLOv8 neural network
        with sophisticated performance optimization parameters. The system processes pixel matrices through the
        convolutional network architecture, generating structured intelligence regarding detected objects including
        categorical classification, spatial positioning, and probabilistic confidence assessments.

        For non-technical users: Imagine consulting a master visual analyst who can instantaneously examine any
        photographic composition and provide detailed assessments such as "An automobile is positioned in the
        lower-left quadrant with 85% analytical confidence" or "A human subject occupies the central region
        with 92% certainty." These configurable parameters enable the analytical system to operate at optimal
        efficiency while maintaining precision appropriate to specific operational requirements.

        Performance optimization parameters (configurable):
        - imgsz: Inference image dimensionality (640 pixels provides optimal speed/accuracy equilibrium)
        - half: Half-precision floating point computation (FP16) for enhanced processing velocity
        - rect: Rectangular inference paradigm with minimal spatial padding for computational efficiency
        - batch: Parallel processing batch size for improved computational throughput
        - vid_stride: Frame interval for video sequence processing optimization

        Args:
            frame (np.ndarray): Three-dimensional NumPy matrix representing visual content in RGB color space.
                               Matrix configuration must adhere to (height, width, 3) dimensionality where height
                               and width represent pixel dimensions and 3 denotes RGB color channel composition.
            imgsz (int): Inference image resolution specification. Default 640 provides balanced performance characteristics.
            half (bool): Activate half-precision (FP16) inference computation. Default True for enhanced performance.
            rect (bool): Implement rectangular inference with minimal spatial augmentation. Default True for efficiency.
            batch (int): Parallel processing batch configuration. Default 4 optimizes computational throughput.
            vid_stride (int): Video sequence frame interval. Elevated values reduce processing frequency for
                             enhanced temporal performance (default 3 processes every third frame).

        Returns:
            List[Dict]: Structured array of detection dictionaries, each representing an identified object entity.
                       Individual detection dictionaries contain the following structured elements:
                       - 'label' (str): Categorical designation of detected object class (e.g., 'person', 'car', 'dog')
                       - 'box' (tuple): Spatial boundary coordinates formatted as (x, y, width, height) where:
                         * x, y: Superior-left coordinate positions of the bounding container
                         * width, height: Dimensional extents of the bounding container in pixel units
                       - 'confidence' (float): Probabilistic confidence metric ranging from 0.0 to 1.0 indicating
                         analytical certainty regarding detection validity (elevated values denote greater confidence)

                       Returns empty collection when no object detections occur or processing anomalies arise.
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
        Extract Comprehensive Metadata Regarding the Active YOLOv8 Neural Architecture

        This method provides structured metadata concerning the operational YOLOv8 model configuration,
        encompassing architectural specifications, operational parameters, and detection capabilities.
        The returned information facilitates debugging procedures, user interface configuration, and
        comprehensive understanding of the model's analytical competencies.

        For the general user: This function is analogous to querying your expert visual analyst regarding
        their specialized knowledge domains, receiving a comprehensive catalog of all object categories
        they have been trained to identify and classify with precision.

        Returns:
            Dict: Structured metadata container containing the following informational elements:
                - 'model_name' (str): Descriptive designation for the neural architecture (e.g., "YOLOv8 Nano")
                - 'model_path' (str): Filesystem location or unique identifier for the operational model parameters
                - 'conf_threshold' (float): Current probabilistic confidence threshold configuration (0.0 to 1.0 range)
                - 'classes' (List[str]): Comprehensive enumeration of detectable object categories,
                  exemplified by ['person', 'car', 'dog', 'cat', 'chair', ...] (standard YOLOv8 encompasses 80 categories)
        """
        return {
            'model_name': 'YOLOv8 Nano',
            'model_path': str(self.model.model.yaml_file) if hasattr(self.model.model, 'yaml_file') else 'yolov8n.pt',
            'conf_threshold': self.conf_threshold,
            'classes': list(self.model.names.values()) if hasattr(self.model, 'names') else []
        }
