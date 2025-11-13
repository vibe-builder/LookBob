"""
Constants for LookBob - Windows Object Detection MVP

This module contains all configuration constants used throughout the application.
Centralizing constants here improves maintainability and makes configuration changes easier.
"""

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
DEFAULT_CONFIDENCE = 0.25      # Default detection confidence threshold (0.0-1.0)
DEFAULT_VID_STRIDE = 3         # Default frame stride for video processing
DEFAULT_IMGSZ = 640           # Default image size for model inference

# =============================================================================
# UI CONFIGURATION
# =============================================================================
WINDOW_WIDTH = 1020           # Main window width (15% smaller than 1200)
WINDOW_HEIGHT = 663           # Main window height (15% smaller than 780)
SIDEBAR_WIDTH = 240           # Sidebar width in pixels
MIN_WINDOW_WIDTH = 850        # Minimum window width (15% smaller than 1000)
MIN_WINDOW_HEIGHT = 595       # Minimum window height (15% smaller than 700)

# =============================================================================
# PROCESSING CONFIGURATION
# =============================================================================
CPU_MONITOR_INTERVAL_MS = 1000  # CPU monitoring update interval (milliseconds)
PROGRESS_UPDATE_INTERVAL = 10   # Update progress every N frames during processing
TEMP_FILE_SUFFIX = '.mp4'       # Suffix for temporary video files

# =============================================================================
# VIDEO PROCESSING
# =============================================================================
DEFAULT_FPS = 30                          # Default FPS for video output
VIDEO_FOURCC = 'mp4v'                     # Video codec four-character code
MIN_VIDEO_EXPORT_BYTES = 1024             # Minimum acceptable size for processed videos

# =============================================================================
# WEBCAM CONFIGURATION
# =============================================================================
WEBCAM_TARGET_FPS = 15                    # Target FPS for webcam processing
WEBCAM_FPS_AVG_WINDOW = 30                # Window size for FPS averaging
WEBCAM_FPS_REPORT_INTERVAL = 1.0          # How often to report FPS (seconds)

# =============================================================================
# UI STYLING - CONSISTENT BLUE THEME
# =============================================================================
ACCENT_BLUE = "#007aff"                   # Primary accent color for all interactive elements
TEXT_PRIMARY = "#ffffff"                  # Main text color (headings, buttons)
TEXT_SECONDARY = "#cccccc"                # Secondary text (labels, descriptions)
TEXT_TERTIARY = "#888888"                 # Tertiary text (hints, muted elements)

# =============================================================================
# ANIMATION TIMING
# =============================================================================
BUTTON_ANIMATION_DURATION_MS = 150        # Button hover/press animation duration
FADE_ANIMATION_DURATION_MS = 300          # Content fade-in animation duration

# =============================================================================
# FILE EXTENSIONS
# =============================================================================
SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
SUPPORTED_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}

# =============================================================================
# CONFIDENCE SLIDER CONFIGURATION
# =============================================================================
CONFIDENCE_MIN = 0.1                     # Minimum confidence threshold (0.0-1.0)
CONFIDENCE_MAX = 0.9                     # Maximum confidence threshold (0.0-1.0)
CONFIDENCE_DEFAULT = 0.25                 # Default confidence threshold (0.0-1.0)

# Slider uses integer values (tenths of percent) for better UX
CONFIDENCE_SLIDER_MIN = 10                # Slider minimum (10 = 0.1 = 10%)
CONFIDENCE_SLIDER_MAX = 90                # Slider maximum (90 = 0.9 = 90%)
CONFIDENCE_SLIDER_DEFAULT = 25            # Slider default (25 = 0.25 = 25%)

# =============================================================================
# ERROR MESSAGES
# =============================================================================
ERROR_NO_FILE = "No file selected"
ERROR_PROCESSING_FAILED = "Processing failed"
ERROR_LOAD_FAILED = "Failed to load file"
ERROR_EXPORT_FAILED = "Export failed"
ERROR_NO_RESULTS = "No results to export"

# =============================================================================
# STATUS MESSAGES
# =============================================================================
STATUS_READY = "Ready"
STATUS_LOADING = "Loading..."
STATUS_PROCESSING = "Processing..."
STATUS_COMPLETE = "Processing complete"
