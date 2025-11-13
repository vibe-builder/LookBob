"""
YOLO Neural Detection Engine for Computer Vision Applications

This module implements advanced object detection capabilities utilizing Ultralytics YOLO models (YOLO11, YOLOv8)
with support for both CPU and GPU acceleration. YOLO11 represents the latest state-of-the-art in real-time object
detection, offering improved accuracy, faster inference, and better small-object detection compared to YOLOv8.

For the general user: Consider this module as a highly specialized visual analyst, trained through extensive machine
learning to examine photographs or video sequences and provide precise cataloging of observable entities. The system
can articulate findings such as "A human figure is present at coordinates (x, y) with 87% confidence" or "An automobile
is detected in the lower quadrant with 92% certainty," achieving these analyses with remarkable computational velocity.

Technical implementation supports multiple YOLO variants:
- YOLO11 nano (yolo11n.pt): Latest model with improved performance and accuracy
- YOLOv8 nano (yolov8n.pt): Legacy model for backward compatibility
- Automatic GPU acceleration when available with intelligent CPU fallback
- OpenVINO optimization for enhanced CPU performance on Intel hardware

Computational specifications:
- Framework: Ultralytics YOLO implementation (https://github.com/ultralytics/ultralytics)
- Model configuration: yolo11n.pt default (6.5 MB memory footprint, optimized for speed and accuracy)
- Processing architecture: Adaptive GPU/CPU execution with automatic device selection
- Input specifications: RGB pixel matrices as NumPy multidimensional arrays
- Output specifications: Structured detection arrays containing categorical labels, spatial boundaries, and probabilistic confidence metrics

Research foundations:
- Ultralytics YOLO11 documentation: https://docs.ultralytics.com/models/yolo11/
- Ultralytics YOLOv8 documentation: https://docs.ultralytics.com/models/yolov8/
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

    def __init__(self, model_path: str = "yolo11n.pt", conf_threshold: float = 0.25, device: str = None, gpu_enabled: bool = True):
        """
        Initialize YOLO Detection Engine with GPU/CPU Support and Model Flexibility

        This constructor establishes a new instance of the YOLO object detection framework with automatic
        hardware acceleration detection and model initialization. The system supports YOLO11 (latest) and
        YOLOv8 (legacy) models with automatic GPU acceleration when available, falling back gracefully to
        CPU execution. The model architecture has been trained on extensive visual datasets comprising
        millions of annotated images, enabling recognition of 80 distinct object categories.

        For the general user: When you initialize this detection system, it's analogous to commissioning a
        specialized analytical laboratory with automatic hardware optimization. The system automatically
        detects available GPU hardware and selects the optimal processing method for maximum performance.

        Args:
            model_path (str): Designated filesystem location for the YOLO neural network weight parameters.
                             When the specified file is absent from local storage, the system will autonomously
                             acquire the model from Ultralytics' official repositories. Default: "yolo11n.pt"
                             (YOLO11 nano variant for optimal performance and accuracy).
            conf_threshold (float): Minimum probabilistic confidence threshold requisite for detection reporting.
                                   Acceptable range spans from 0.0 (inclusive reporting of all detections) to
                                   1.0 (exclusive reporting of highly confident detections). Default: 0.25.
            device (str): Hardware device specification for inference execution. Options:
                         - None: Automatic device selection (GPU if available, otherwise CPU)
                         - 'cpu': Force CPU execution regardless of GPU availability
                         - 'cuda' or 'cuda:0': Use first CUDA-compatible GPU
                         - 'cuda:1': Use second CUDA-compatible GPU, etc.
                         Default: None (automatic selection).
            gpu_enabled (bool): Enable GPU acceleration when available. When False, forces CPU execution
                               even if GPU hardware is detected. Default: True.
        """
        # Input validation
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("Model path must be a non-empty string")

        if not isinstance(conf_threshold, (int, float)) or not (0.0 <= conf_threshold <= 1.0):
            raise ValueError("Confidence threshold must be a number between 0.0 and 1.0")

        self.conf_threshold = float(conf_threshold)
        self.model_path = model_path
        self.device = device
        self.gpu_enabled = gpu_enabled
        self.gpu_available = False
        self.selected_device = 'cpu'  # Default to CPU

        # Detect GPU availability
        self._detect_gpu()

        try:
            print(f"Loading YOLO model: {model_path}")
            print("Note: If this is your first run, the model will be downloaded automatically (~6-7MB)")

            self.model = YOLO(model_path)

            # Verify model loaded correctly
            if self.model is None:
                raise RuntimeError("Model loaded but is None")

            # Move model to selected device
            if self.gpu_available and self.gpu_enabled and self.device != 'cpu':
                try:
                    self.model.to(self.selected_device)
                    print(f"✓ YOLO model loaded successfully on {self.selected_device.upper()}: {model_path}")
                except Exception as gpu_error:
                    print(f"Warning: Failed to move model to GPU ({gpu_error}), using CPU")
                    self.selected_device = 'cpu'
                    self.model.to('cpu')
                    print(f"✓ YOLO model loaded successfully on CPU: {model_path}")
            else:
                self.model.to('cpu')
                print(f"✓ YOLO model loaded successfully on CPU: {model_path}")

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

    def _detect_gpu(self):
        """
        Detect and configure GPU availability for hardware-accelerated inference.

        This method automatically detects CUDA-compatible GPU hardware and configures the
        optimal device for model execution. It implements intelligent device selection with
        automatic CPU fallback when GPU resources are unavailable or disabled.

        Device selection priority:
        1. User-specified device parameter (if provided)
        2. First available CUDA GPU (if gpu_enabled=True)
        3. CPU fallback (always available)

        Updates instance attributes:
        - self.gpu_available: Boolean indicating GPU detection status
        - self.selected_device: String identifier for selected execution device
        """
        try:
            import torch
            
            # Check if CUDA is available
            if torch.cuda.is_available():
                self.gpu_available = True
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
                
                # Determine device selection
                if self.device is not None:
                    # User specified device
                    if self.device.lower() == 'cpu':
                        self.selected_device = 'cpu'
                        print(f"GPU available ({gpu_name}) but CPU forced by user configuration")
                    else:
                        # Validate user-specified GPU device
                        try:
                            if 'cuda' in self.device.lower():
                                device_id = int(self.device.split(':')[1]) if ':' in self.device else 0
                                if device_id < gpu_count:
                                    self.selected_device = self.device
                                    print(f"✓ GPU detected: {gpu_name} (Device: {self.device})")
                                else:
                                    print(f"Warning: GPU device {self.device} not found, using cuda:0")
                                    self.selected_device = 'cuda:0'
                            else:
                                self.selected_device = 'cuda:0'
                        except:
                            self.selected_device = 'cuda:0'
                            print(f"✓ GPU detected: {gpu_name} (Device: cuda:0)")
                elif self.gpu_enabled:
                    # Auto-select first GPU
                    self.selected_device = 'cuda:0'
                    print(f"✓ GPU detected and enabled: {gpu_name} (Device: cuda:0)")
                else:
                    self.selected_device = 'cpu'
                    print(f"GPU available ({gpu_name}) but disabled by configuration")
            else:
                self.gpu_available = False
                self.selected_device = 'cpu'
                print("No CUDA-compatible GPU detected, using CPU")
                
        except ImportError:
            self.gpu_available = False
            self.selected_device = 'cpu'
            print("PyTorch not available or CUDA not supported, using CPU")
        except Exception as e:
            self.gpu_available = False
            self.selected_device = 'cpu'
            print(f"GPU detection failed ({e}), using CPU")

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
            # Run inference with optimizations and device specification
            results = self.model(
                frame,
                conf=self.conf_threshold,
                verbose=False,
                imgsz=imgsz,      # Configurable image size for inference
                half=half,        # Configurable half-precision inference
                rect=rect,        # Configurable rectangular inference
                batch=batch,      # Configurable batch processing
                vid_stride=vid_stride,  # Configurable video frame stride
                device=self.selected_device  # Use configured device (GPU or CPU)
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
        # Determine model name based on path
        model_name = "YOLO11 Nano" if "yolo11" in self.model_path.lower() else "YOLOv8 Nano"
        
        return {
            'model_name': model_name,
            'model_path': str(self.model.model.yaml_file) if hasattr(self.model.model, 'yaml_file') else self.model_path,
            'conf_threshold': self.conf_threshold,
            'device': self.selected_device,
            'gpu_available': self.gpu_available,
            'gpu_enabled': self.gpu_enabled,
            'classes': list(self.model.names.values()) if hasattr(self.model, 'names') else []
        }
