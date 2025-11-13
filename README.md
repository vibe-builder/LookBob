# LookBob: A Windows-Based Object Detection System

LookBob represents a practical implementation of modern computer vision technology, specifically designed as a desktop application for object detection in visual media. This system employs artificial intelligence to analyze photographic and videographic content entirely within the local computing environment, requiring neither network connectivity nor specialized graphics hardware.

For the general user: Consider LookBob as an intelligent visual assistant capable of examining your personal photographs or recorded experiences, systematically identifying and cataloging objects such as human figures, vehicles, animals, and household furnishings. The application provides immediate visual feedback through precisely positioned bounding boxes and descriptive annotations.

## Operational Principles

LookBob leverages the YOLOv8 (You Only Look Once, version 8) neural network architecture for real-time object detection. Upon loading visual content, the system executes a carefully orchestrated sequence of computational operations:

1. **Content Analysis**: Employs the YOLOv8 nano variant, an optimized lightweight implementation of the YOLOv8 framework designed for computational efficiency
2. **Spatial Localization**: Generates precise rectangular boundaries around detected objects using coordinate-based bounding boxes
3. **Semantic Classification**: Assigns categorical labels to identified objects with associated confidence metrics
4. **Result Preservation**: Enables archival storage of annotated content in standard file formats

The system is architected with privacy preservation as a fundamental principle - all computational processing occurs within the local environment, ensuring complete data sovereignty.

## System Capabilities

- **Localized Neural Processing**: Implements the YOLOv8 nano architecture from Ultralytics for autonomous object detection within the computational environment
- **Refined User Interface**: Presents a meticulously designed dark-theme interface adhering to contemporary Windows 11 aesthetic principles
- **Intuitive Media Ingestion**: Supports direct manipulation through drag-and-drop mechanisms for prevalent image formats (JPG, PNG, BMP) and video containers (MP4, AVI, MOV, MKV, WMV)
- **Dynamic Webcam Integration**: Provides real-time video stream processing from default camera devices with continuous object detection and performance metrics
- **Visual Annotation Framework**: Renders spatial boundaries with categorical labels and probabilistic confidence indicators
- **Comprehensive Export Facilities**: Enables preservation of annotated media alongside structured JSON representations of detection metadata
- **Computational Efficiency**: Operates exclusively on CPU architecture with automatic OpenVINO acceleration when available, eliminating dependency on discrete graphics processors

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

Upon initial execution, the system will autonomously acquire the YOLOv8 nano model (approximately 6MB) from Ultralytics' official repositories.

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
- **Computational Resources**: Contemporary Windows-compatible computing platform with CPU architecture (discrete graphics processing units unnecessary)
- **Storage Allocation**: Approximately 100MB for application components and dependencies, supplemented by 6MB for the YOLOv8 model weights
- **Display Environment**: Graphical desktop environment required for GUI operations (Windows Remote Desktop or X11 forwarding supported)

## Architectural Analysis

The system architecture is structured around four primary computational modules, each serving distinct functional responsibilities within the object detection pipeline:

- **`detector.py`**: Encapsulates the Ultralytics YOLOv8 framework with comprehensive input validation and automatic OpenVINO runtime optimization for enhanced CPU inference performance
- **`processor.py`**: Manages media ingestion with rigorous validation protocols and implements direct-to-disk frame streaming to minimize memory consumption during video processing
- **`ui.py`**: Implements the PyQt6 graphical interface utilizing Fluent Design components, providing real-time system monitoring and webcam control mechanisms
- **`main.py`**: Orchestrates multi-threaded execution, background processing operations, real-time webcam inference, performance metrics reporting, and export workflow management

The application employs a background worker thread architecture to ensure that computationally intensive video processing and webcam operations do not impede user interface responsiveness.

## Technical Foundations and Acknowledgments

- **Neural Architecture**: Ultralytics YOLOv8 framework (https://github.com/ultralytics/ultralytics) - contemporary state-of-the-art object detection implementation
- **Computer Vision Infrastructure**: OpenCV library (https://opencv.org/) - established computer vision and image processing toolkit
- **Graphical Interface Framework**: PyQt6 (https://www.qt.io/) - Python interface bindings for the Qt application framework
- **Design Methodology**: Informed by Microsoft Windows 11 Fluent Design System principles (https://docs.microsoft.com/en-us/windows/apps/design/)

## Windows Executable Packaging

The system can be compiled into a standalone executable artifact for autonomous deployment:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed \
  --add-data "src/yolov8n.pt;." \
  --add-data "src/yolov8n_openvino_model;yolov8n_openvino_model" \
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

This implementation represents a proof-of-concept prototype with deliberate architectural simplifications:
- Operating system specificity limited to Windows platform (purposefully designed for this environment)
- Employs the YOLOv8 nano configuration balancing computational efficiency against detection precision
- Webcam functionality restricted to primary camera device (index 0) with optimization for brief operational periods
- Detection scope confined to the 80 categorical classes comprising the YOLOv8 training dataset

## Academic and Developmental Contributions

This project serves as an educational framework demonstrating practical applications of computer vision and graphical user interface development. Researchers and students are encouraged to examine the codebase and adapt it for pedagogical purposes.
