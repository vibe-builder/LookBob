# LookBob - Windows Object Detection MVP

LookBob is a straightforward desktop application that helps you identify objects in photos and videos using artificial intelligence. It works entirely on your computer without requiring internet access or expensive graphics cards.

For everyday users: Imagine having a helpful assistant who can look at your family photos or vacation videos and point out "Here's a person," "There's a car," or "I see a dog." LookBob does exactly this, drawing colored boxes around objects it finds and telling you what they are.

## What It Does

LookBob uses a pre-trained artificial intelligence model called YOLOv8 to analyze your images and videos. When you load a photo or video, the app:

1. **Analyzes the content** using YOLOv8 nano, a lightweight version of the YOLOv8 object detection model
2. **Draws green boxes** around objects it finds (like people, cars, animals, furniture, etc.)
3. **Adds labels** showing what each object is and how confident the AI is in its identification
4. **Lets you save** the annotated results as new files

The app is designed to be simple and respectful of your privacy - all processing happens on your computer and nothing is sent to external servers.

## Features

- **Offline AI Detection**: Uses the YOLOv8 nano model from Ultralytics to detect objects locally on your computer
- **Simple Interface**: Clean, dark-themed interface inspired by Windows 11 design principles
- **Easy File Loading**: Drag and drop support for common image (JPG, PNG, BMP) and video (MP4, AVI, MOV, MKV, WMV) formats
- **Real-Time Webcam Mode**: Toggle “Webcam Mode” to stream live video from your default camera with continuous detection and FPS feedback
- **Visual Results**: Green bounding boxes with white text labels showing object names and confidence scores
- **Export Options**: Save annotated images/videos plus JSON files containing detection details
- **Lightweight Design**: Runs on CPU only - no expensive graphics card needed (OpenVINO is used automatically when available for extra speed)

## Installation

Getting started is straightforward:

1. **Download the code**: Clone this repository or download the ZIP file
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   This installs PyQt6 (for the user interface), OpenCV (for image processing), and Ultralytics (for the YOLOv8 model).
3. **Run the application**:
   ```bash
   python src/main.py
   ```

The first time you run it, LookBob will automatically download the YOLOv8 nano model (about 6MB) from Ultralytics' servers.

## How to Use

1. **Start the app** by running the command above
2. **Load media** by dragging a photo or video file into the drop zone, or click "Load File"
3. **Process the content** by clicking the "Process" button - this runs the AI analysis
4. **Review results** in the split view showing your original file alongside the annotated version
5. **Export results** by clicking "Export" and choosing a save location

### Webcam Mode

1. Toggle **Webcam Mode** in the sidebar to switch from file processing to live capture
2. Click **Start Webcam** to begin streaming; detections and FPS are shown in real time
3. Click **Stop Webcam** (or toggle the switch off) to end streaming
4. Webcam processing runs locally and automatically adapts to OpenVINO when available

## System Requirements

- **Operating System**: Windows 10 or Windows 11
- **Python Version**: Python 3.8 or newer
- **Hardware**: Any modern Windows computer (CPU-only, no graphics card required)
- **Storage**: About 100MB for the application and dependencies, plus the YOLOv8 model (6MB)

## How It Works (Technical Details)

LookBob is built with four main components:

- **`detector.py`**: Wraps Ultralytics' YOLOv8 model, validates inputs, and automatically exports/loads an OpenVINO-optimized runtime for faster CPU inference when possible.
- **`processor.py`**: Loads media with robust validation and streams video frames directly to disk to avoid high memory usage.
- **`ui.py`**: Provides the PyQt6 interface with Fluent Design widgets, live CPU monitoring, and webcam controls.
- **`main.py`**: Coordinates threading, processing workers, real-time webcam inference, FPS reporting, and export workflows.

The app uses a background worker thread so that long-running video and webcam jobs do not block the user interface.

## Sources and Credits

- **YOLOv8 Model**: Ultralytics YOLOv8 (https://github.com/ultralytics/ultralytics) - a state-of-the-art object detection model
- **Computer Vision**: OpenCV library (https://opencv.org/) - industry-standard computer vision tools
- **User Interface**: PyQt6 (https://www.qt.io/) - Python bindings for the Qt application framework
- **UI Design**: Inspired by Windows 11 Fluent Design System (https://docs.microsoft.com/en-us/windows/apps/design/)

## Packaging for Windows

You can bundle LookBob into a standalone `.exe` that runs offline:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed \
  --add-data "src/yolov8n.pt;." \
  --add-data "src/yolov8n_openvino_model;yolov8n_openvino_model" \
  src/main.py
```

If PyInstaller raises import warnings for Ultralytics, add a hook file named `hook-ultralytics.py` with:

```python
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files('ultralytics')
hiddenimports = collect_submodules('ultralytics')
```

Place the hook in a `hooks/` directory and run PyInstaller with `--additional-hooks-dir hooks`.

## Profiling & Performance Testing

- **Quick FPS check**: In webcam mode the status bar prints live FPS averaged over several frames.
- **CPU profiling**: Run `python -m cProfile -o profile.out src/main.py` and analyse with `python -m pstats profile.out`.
- **Offline validation**: After the YOLO model downloads once, disconnect from the internet and rerun `python src/main.py` to ensure fully offline operation.

## Limitations

This is a proof-of-concept application with some intentional simplifications:
- Works only on Windows (designed specifically for this platform)
- Uses the lightweight YOLOv8 nano model (balances speed vs. accuracy)
- Real-time webcam support is single-camera (index 0) and intended for short sessions
- Limited to the 80 object classes that YOLOv8 was trained on

## Contributing

This is an educational project demonstrating practical computer vision and GUI development. Feel free to explore the code and modify it for your own learning purposes.
