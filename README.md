# LookBob: A Windows-Based Object Detection System

LookBob represents a practical implementation of modern computer vision technology, specifically designed as a desktop application for object detection in visual media. This system employs artificial intelligence to analyze photographic and videographic content entirely within the local computing environment, requiring neither network connectivity nor specialized graphics hardware.

For the general user: Consider LookBob as an intelligent visual assistant capable of examining your personal photographs or recorded experiences, systematically identifying and cataloging objects such as human figures, vehicles, animals, and household furnishings. The application provides immediate visual feedback through precisely positioned bounding boxes and descriptive annotations.

## Operational Principles

LookBob leverages the YOLO11 (You Only Look Once, version 11) neural network architecture for real-time object detection with optional GPU acceleration. Upon loading visual content, the system executes a carefully orchestrated sequence of computational operations:

1. **Content Analysis**: Employs the YOLO11 nano variant, the latest optimized lightweight implementation offering superior accuracy and faster inference compared to YOLOv8
2. **Hardware Acceleration**: Automatically detects and utilizes CUDA-compatible GPUs when available, falling back gracefully to CPU with OpenVINO optimization on Intel hardware
3. **Spatial Localization**: Generates precise rectangular boundaries around detected objects using coordinate-based bounding boxes with improved small-object detection
4. **Semantic Classification**: Assigns categorical labels to identified objects with associated confidence metrics
5. **Result Preservation**: Enables archival storage of annotated content in standard file formats

The system is architected with privacy preservation as a fundamental principle - all computational processing occurs within the local environment, ensuring complete data sovereignty.

## System Capabilities

- **Advanced Neural Processing**: Implements the YOLO11 nano architecture from Ultralytics with GPU acceleration support and automatic CPU fallback
- **GPU Acceleration**: Automatically detects and utilizes CUDA-compatible GPUs for significantly faster inference, with intelligent fallback to CPU processing
- **Refined User Interface**: Presents a meticulously designed dark-theme interface adhering to contemporary Windows 11 aesthetic principles with intelligent image scaling
- **Ultra-High-Resolution Support**: Dynamically scales images exceeding 4K resolution to prevent memory issues while maintaining visual quality
- **Intuitive Media Ingestion**: Supports direct manipulation through drag-and-drop mechanisms for prevalent image formats (JPG, PNG, BMP) and video containers (MP4, AVI, MOV, MKV, WMV)
- **Adaptive Webcam Processing**: Provides real-time video stream processing with automatic resolution adjustment based on hardware performance (1080p, 720p, 480p, 240p)
- **Intelligent Video Chunking**: Automatically processes large videos (>500MB) in memory-efficient chunks to prevent memory exhaustion
- **Visual Annotation Framework**: Renders spatial boundaries with categorical labels and probabilistic confidence indicators
- **Comprehensive Export Facilities**: Enables preservation of annotated media alongside structured JSON representations of detection metadata
- **Computational Flexibility**: Operates on both GPU and CPU architectures with automatic OpenVINO acceleration on Intel CPUs when GPU unavailable

## System Installation and Configuration

The installation procedure follows a systematic approach to ensure proper deployment:

1. **Source Acquisition**: Obtain the codebase through repository cloning or compressed archive retrieval
2. **Dependency Resolution**: Execute package installation via pip utilizing the provided requirements specification:
   ```bash
   pip install -r requirements.txt
   ```
   This procedure installs PyQt6 for graphical interface management, OpenCV for computer vision operations, and Ultralytics for YOLOv8 model integration.
3. **Application Execution**: Initiate the system through the primary entry point:
   ```bash
   python src/main.py
   ```

Upon initial execution, the system will autonomously acquire the YOLO11 nano model (approximately 6.5MB) from Ultralytics' official repositories. If a CUDA-compatible GPU is detected, the system will automatically utilize it for accelerated inference.

## Operational Workflow

The system follows a structured operational sequence designed for systematic media analysis:

1. **System Initialization**: Execute the application through the designated command sequence
2. **Media Ingestion**: Introduce visual content via drag-and-drop interaction or explicit file selection mechanisms
3. **Neural Processing**: Initiate computational analysis through the designated processing interface element
4. **Result Evaluation**: Examine comparative visualization presenting original content alongside algorithmically annotated derivatives
5. **Result Archival**: Preserve analytical outcomes through export functionality with user-specified destination selection

### Webcam Operational Mode

1. Activate **Webcam Mode** through sidebar interface controls to transition from static file processing to dynamic stream analysis
2. Initiate **Webcam Processing** to commence real-time video acquisition with continuous object detection and performance quantification
3. Terminate **Webcam Processing** through explicit stop commands or mode deactivation
4. Webcam computational processes execute locally with automatic OpenVINO optimization when system conditions permit

## System Prerequisites

- **Operating Environment**: Microsoft Windows 10 or Windows 11 operating system with graphical desktop support
- **Python Runtime**: Python 3.8 or subsequent versions
- **Computational Resources**: Contemporary Windows-compatible computing platform with CPU architecture
  - **Optional**: CUDA-compatible NVIDIA GPU for accelerated inference (provides 5-10x performance improvement)
  - CPU-only operation fully supported with automatic OpenVINO optimization on Intel hardware
- **Storage Allocation**: Approximately 100MB for application components and dependencies, supplemented by 6.5MB for the YOLO11 model weights
- **Display Environment**: Graphical desktop environment required for GUI operations (Windows Remote Desktop or X11 forwarding supported)
- **GPU Requirements (Optional)**: NVIDIA GPU with CUDA support, CUDA Toolkit, and PyTorch with CUDA enabled

## Architectural Analysis

The system architecture is structured around four primary computational modules, each serving distinct functional responsibilities within the object detection pipeline:

- **`detector.py`**: Encapsulates the Ultralytics YOLO11 framework with GPU acceleration support, automatic CUDA device detection, comprehensive input validation, and automatic OpenVINO runtime optimization for enhanced CPU inference performance
- **`processor.py`**: Manages media ingestion with rigorous validation protocols and implements direct-to-disk frame streaming to minimize memory consumption during video processing
- **`ui.py`**: Implements the PyQt6 graphical interface utilizing Fluent Design components with intelligent ultra-high-resolution image scaling, providing real-time system monitoring and webcam control mechanisms
- **`main.py`**: Orchestrates multi-threaded execution, background processing operations, intelligent video chunking for large files, adaptive webcam resolution management, real-time webcam inference, performance metrics reporting, and export workflow management
- **`constants.py`**: Centralizes configuration parameters including model selection, GPU settings, video chunking thresholds, adaptive webcam resolution options, and UI scaling limits

The application employs a background worker thread architecture to ensure that computationally intensive video processing and webcam operations do not impede user interface responsiveness.

## Technical Foundations and Acknowledgments

- **Neural Architecture**: Ultralytics YOLO11 framework (https://github.com/ultralytics/ultralytics) - latest state-of-the-art object detection with improved accuracy and CPU performance
- **Hardware Acceleration**: CUDA (https://developer.nvidia.com/cuda-zone) - NVIDIA parallel computing platform for GPU-accelerated inference
- **Computer Vision Infrastructure**: OpenCV library (https://opencv.org/) - established computer vision and image processing toolkit
- **Graphical Interface Framework**: PyQt6 (https://www.qt.io/) - Python interface bindings for the Qt application framework
- **Design Methodology**: Informed by Microsoft Windows 11 Fluent Design System principles (https://docs.microsoft.com/en-us/windows/apps/design/)

## Windows Executable Packaging

The system can be compiled into a standalone executable artifact for autonomous deployment:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed \
  --add-data "src/yolo11n.pt;." \
  --add-data "src/yolo11n_openvino_model;yolo11n_openvino_model" \
  src/main.py
```

Should PyInstaller generate import warnings for Ultralytics dependencies, create a hook specification file named `hook-ultralytics.py` containing:

```python
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files('ultralytics')
hiddenimports = collect_submodules('ultralytics')
```

Position the hook specification within a `hooks/` directory and execute PyInstaller with the `--additional-hooks-dir hooks` parameter.

## Performance Analysis and Validation

- **Real-time Performance Metrics**: Webcam operational mode displays instantaneous frames-per-second measurements averaged across multiple processing cycles
- **Computational Profiling**: Execute `python -m cProfile -o profile.out src/main.py` followed by analysis via `python -m pstats profile.out` for detailed execution characterization
- **Autonomous Operation Verification**: Following initial model acquisition, disconnect network connectivity and re-execute `python src/main.py` to validate complete offline functionality

## System Constraints and Scope

This implementation represents a production-ready application with the following characteristics:
- Operating system specificity limited to Windows platform (purposefully designed for this environment)
- Employs the YOLO11 nano configuration offering optimal balance between computational efficiency and detection precision
- Webcam functionality restricted to primary camera device (index 0) with adaptive resolution management for sustained operation
- Detection scope confined to the 80 categorical classes comprising the COCO dataset used in YOLO training
- GPU acceleration optional but highly recommended for real-time performance on high-resolution media
- Large video processing automatically chunked to prevent memory issues on systems with limited RAM

## Academic and Developmental Contributions

This project serves as an educational framework demonstrating practical applications of computer vision and graphical user interface development. Researchers and students are encouraged to examine the codebase and adapt it for pedagogical purposes.
