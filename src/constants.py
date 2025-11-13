"""
Configuration Constants for Object Detection Application Architecture

This module encompasses the comprehensive collection of configuration constants essential to the LookBob
object detection system's operational framework. Centralization of these parameters within a dedicated
module facilitates enhanced maintainability and streamlines configuration modifications throughout
the application ecosystem.
"""

# =============================================================================
# NEURAL NETWORK MODEL CONFIGURATION PARAMETERS
# =============================================================================
DEFAULT_MODEL = "yolo11n.pt"   # Default model: YOLO11 nano for optimal CPU performance and accuracy
LEGACY_MODEL_V8 = "yolov8n.pt" # Legacy YOLOv8 nano model for backward compatibility
DEFAULT_CONFIDENCE = 0.25      # Default probabilistic confidence threshold for detection acceptance (0.0-1.0 range)
DEFAULT_VID_STRIDE = 3         # Default temporal frame interval for video sequence processing optimization
DEFAULT_IMGSZ = 640           # Default spatial resolution for neural network inference operations
GPU_ENABLED = True            # Enable GPU acceleration when available (falls back to CPU automatically)
GPU_DEVICE = None             # GPU device index (None = auto-select, 0 = first GPU, 1 = second GPU, etc.)

# =============================================================================
# GRAPHICAL USER INTERFACE CONFIGURATION SPECIFICATIONS
# =============================================================================
WINDOW_WIDTH = 1020           # Primary application window horizontal dimension (optimized proportion relative to 1200px reference)
WINDOW_HEIGHT = 663           # Primary application window vertical dimension (optimized proportion relative to 780px reference)
SIDEBAR_WIDTH = 240           # Control panel lateral dimension specification in pixel units
MIN_WINDOW_WIDTH = 850        # Minimum allowable window horizontal dimension (optimized proportion relative to 1000px reference)
MIN_WINDOW_HEIGHT = 595       # Minimum allowable window vertical dimension (optimized proportion relative to 700px reference)
MAX_IMAGE_DISPLAY_WIDTH = 3840  # Maximum image width before applying scaling (4K resolution)
MAX_IMAGE_DISPLAY_HEIGHT = 2160 # Maximum image height before applying scaling (4K resolution)
IMAGE_SCALE_QUALITY = True    # Use high-quality smooth scaling for image display

# =============================================================================
# COMPUTATIONAL PROCESSING CONFIGURATION PARAMETERS
# =============================================================================
CPU_MONITOR_INTERVAL_MS = 1000  # Central processing unit performance monitoring refresh interval (milliseconds)
PROGRESS_UPDATE_INTERVAL = 10   # Operational progress reporting frequency during frame processing sequences
TEMP_FILE_SUFFIX = '.mp4'       # File extension designation for transient video artifacts

# =============================================================================
# VIDEO SEQUENCE PROCESSING CONFIGURATION
# =============================================================================
DEFAULT_FPS = 30                          # Default temporal frame rate specification for video output sequences
VIDEO_FOURCC = 'mp4v'                     # Four-character codec identifier for video compression standard
MIN_VIDEO_EXPORT_BYTES = 1024             # Minimum acceptable file size threshold for processed video artifacts
VIDEO_CHUNK_SIZE_MB = 500                 # Maximum video chunk size in MB for memory-efficient processing
VIDEO_CHUNK_OVERLAP_FRAMES = 5            # Frame overlap between chunks to maintain detection continuity

# =============================================================================
# REAL-TIME WEBCAM ACQUISITION CONFIGURATION
# =============================================================================
WEBCAM_TARGET_FPS = 15                    # Target temporal frame rate for real-time webcam processing operations
WEBCAM_FPS_AVG_WINDOW = 30                # Temporal window dimension for frame rate averaging computations
WEBCAM_FPS_REPORT_INTERVAL = 1.0          # Reporting frequency interval for performance metrics (seconds)
WEBCAM_ADAPTIVE_RESOLUTION = True         # Enable adaptive resolution based on hardware performance
WEBCAM_RESOLUTION_OPTIONS = [             # Available resolution options (width, height) in descending order
    (1920, 1080),  # 1080p - High quality
    (1280, 720),   # 720p - Balanced
    (640, 480),    # 480p - Performance
    (320, 240)     # 240p - Maximum performance
]
WEBCAM_MIN_FPS_THRESHOLD = 10             # Minimum acceptable FPS before reducing resolution

# =============================================================================
# GRAPHICAL USER INTERFACE AESTHETIC SPECIFICATIONS - COHERENT BLUE PALETTE
# =============================================================================
ACCENT_BLUE = "#007aff"                   # Principal accent chromatic designation for interactive interface elements
TEXT_PRIMARY = "#ffffff"                  # Primary textual chromatic specification (headers, interactive controls)
TEXT_SECONDARY = "#cccccc"                # Secondary textual chromatic specification (descriptive labels, annotations)
TEXT_TERTIARY = "#888888"                 # Tertiary textual chromatic specification (contextual hints, subdued elements)

# =============================================================================
# VISUALIZATION MODE CONFIGURATION PARAMETERS
# =============================================================================
VIEW_MODE_SPLIT = "split"                       # Routing identifier for comparative split visualization paradigm
VIEW_MODE_ORIGINAL = "original"                 # Routing identifier for pristine source material visualization
VIEW_MODE_ANNOTATED = "annotated"               # Routing identifier for algorithmically enhanced visualization
VIEW_MODE_DEFAULT = VIEW_MODE_SPLIT             # Default visualization paradigm upon system initialization

# =============================================================================
# ANIMATIONAL TIMING SPECIFICATIONS
# =============================================================================
BUTTON_ANIMATION_DURATION_MS = 150        # Interactive control animation duration for hover/press state transitions
FADE_ANIMATION_DURATION_MS = 300          # Content visibility transition animation duration specification
VIEW_TRANSITION_DURATION_MS = 300         # Inter-modal visualization transition animation duration

# =============================================================================
# COMPATIBLE FILE FORMAT EXTENSIONS
# =============================================================================
SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
SUPPORTED_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}

# =============================================================================
# DETECTION CONFIDENCE THRESHOLD CONFIGURATION
# =============================================================================
CONFIDENCE_MIN = 0.1                     # Minimum acceptable confidence threshold specification (0.0-1.0 range)
CONFIDENCE_MAX = 0.9                     # Maximum acceptable confidence threshold specification (0.0-1.0 range)
CONFIDENCE_DEFAULT = 0.25                 # Default confidence threshold operational parameter (0.0-1.0 range)

# Interface control utilizes integer representation (decimals of percent) for enhanced user experience
CONFIDENCE_SLIDER_MIN = 10                # Control minimum boundary (10 = 0.1 = 10% confidence)
CONFIDENCE_SLIDER_MAX = 90                # Control maximum boundary (90 = 0.9 = 90% confidence)
CONFIDENCE_SLIDER_DEFAULT = 25            # Control default position (25 = 0.25 = 25% confidence)

# =============================================================================
# STANDARDIZED ERROR COMMUNICATION MESSAGES
# =============================================================================
ERROR_NO_FILE = "No file selected"
ERROR_PROCESSING_FAILED = "Processing failed"
ERROR_LOAD_FAILED = "Failed to load file"
ERROR_EXPORT_FAILED = "Export failed"
ERROR_NO_RESULTS = "No results to export"

# =============================================================================
# OPERATIONAL STATUS COMMUNICATION MESSAGES
# =============================================================================
STATUS_READY = "Ready"
STATUS_LOADING = "Loading..."
STATUS_PROCESSING = "Processing..."
STATUS_COMPLETE = "Processing complete"
