"""
Utility functions for LookBob - Windows Object Detection MVP

This module provides helper functions for image processing, system monitoring,
and UI utilities that support the main application components.
"""

import psutil
import numpy as np
from PyQt6.QtGui import QPixmap, QImage, QPainter, QBrush, QColor
from PyQt6.QtCore import Qt
from typing import Tuple, Optional


def numpy_to_pixmap(image: np.ndarray) -> QPixmap:
    """
    Converts a NumPy RGB image array to a QPixmap for display in PyQt6 widgets.

    This function efficiently converts computer vision image data (NumPy arrays) into
    Qt's native image format (QPixmap) that can be displayed in GUI components like
    QLabel. The conversion handles different image formats and ensures proper color
    representation.

    For non-technical users: This is like translating from one image language (NumPy arrays
    used by computer vision libraries) to another (Qt's QPixmap used by the user interface).

    Args:
        image (np.ndarray): A three-dimensional NumPy array representing an RGB image with
                           shape (height, width, 3). Values should be in the range [0, 255].

    Returns:
        QPixmap: A Qt pixmap object ready for display in PyQt6 widgets. Returns an empty
                QPixmap if the input is invalid or conversion fails.

    Technical details:
    - Handles RGB to RGBA conversion for QImage compatibility
    - Uses efficient memory copying without unnecessary allocations
    - Supports standard image dimensions used in computer vision applications
    """
    if image is None or image.size == 0:
        return QPixmap()

    try:
        height, width = image.shape[:2]

        # Ensure we have a 3-channel RGB image
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Convert RGB to RGBA for QImage (add alpha channel)
            rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
            rgba_image[:, :, :3] = image  # Copy RGB channels
            rgba_image[:, :, 3] = 255     # Set alpha to fully opaque

            # Create QImage from the RGBA array
            qimage = QImage(rgba_image.data, width, height, width * 4, QImage.Format.Format_RGBA8888)

            return QPixmap.fromImage(qimage)
        else:
            # Fallback for other formats (though we primarily use RGB)
            return QPixmap()

    except Exception as e:
        print(f"Error converting NumPy array to QPixmap: {e}")
        return QPixmap()


def get_cpu_usage() -> float:
    """
    Retrieves the current CPU usage percentage across all cores.

    This function monitors system CPU utilization, which is useful for performance
    monitoring during intensive computer vision operations like YOLO inference.
    The measurement provides an interval-based average to avoid instantaneous spikes.

    For non-technical users: This is like checking how hard your computer's brain
    (the CPU) is working, expressed as a percentage from 0% (idle) to 100% (fully busy).

    Returns:
        float: CPU usage percentage as a value between 0.0 and 100.0. Returns 0.0
              if CPU monitoring is unavailable or fails.

    Technical details:
    - Uses psutil library for cross-platform CPU monitoring
    - Measures usage across all CPU cores combined
    - Returns an interval average (typically 0.1-1.0 seconds) rather than instantaneous usage
    - Handles permission and system compatibility issues gracefully

    Sources:
    - psutil documentation: https://psutil.readthedocs.io/
    """
    try:
        # Get CPU usage percentage over a short interval for accuracy
        # interval=0.1 means measure over 100ms
        cpu_percent = psutil.cpu_percent(interval=0.1)
        return round(cpu_percent, 1)
    except Exception as e:
        print(f"Error getting CPU usage: {e}")
        return 0.0


# Note: Removed unused utility functions to keep the codebase clean
# The following functions were removed as they were not used anywhere in the codebase:
# - resize_frame: Not called in any module
# - create_rounded_pixmap: Not called in any module
# - format_cpu_display: Not called in any module (CPU display uses f-string directly)
# - format_file_size: Not called in any module