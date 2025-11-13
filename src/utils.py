"""
Utility Functions for Computer Vision and System Integration Operations

This module provides specialized utility functions supporting image processing operations, system performance monitoring,
and graphical user interface utilities essential to the primary application components within the LookBob ecosystem.
"""

import psutil
import numpy as np
from PyQt6.QtGui import QPixmap, QImage, QPainter, QBrush, QColor
from PyQt6.QtCore import Qt
from typing import Tuple, Optional


def numpy_to_pixmap(image: np.ndarray) -> QPixmap:
    """
    Transform NumPy Matrix Representation to Qt Pixmap Format for Graphical Display

    This function efficiently converts computer vision image matrices (NumPy arrays) into Qt's native
    graphical format (QPixmap) suitable for rendering within PyQt6 interface components such as QLabel widgets.
    The transformation manages diverse image specifications while ensuring accurate color representation.

    For the general user: This operation serves as a translational mechanism between distinct image representation
    paradigms - the numerical matrices employed by computer vision frameworks and the graphical objects utilized
    by user interface systems.

    Args:
        image (np.ndarray): Three-dimensional NumPy matrix representing visual content in RGB color space.
                           Matrix configuration must conform to (height, width, 3) dimensionality where height
                           and width denote pixel dimensions and 3 represents RGB color channel composition.

    Returns:
        QPixmap: Qt pixmap object prepared for rendering within PyQt6 interface components. Returns empty
                pixmap when input validation fails or transformation encounters anomalies.

    Technical specifications:
    - Manages RGB to RGBA conversion protocol for QImage framework compatibility
    - Implements memory-efficient data transfer without redundant allocation operations
    - Accommodates standard dimensional parameters prevalent in computer vision applications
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
    Extract Current Central Processing Unit Utilization Metrics

    This function monitors system-wide CPU resource consumption, providing essential performance quantification
    during computationally intensive computer vision operations such as YOLO neural network inference. The
    measurement methodology employs interval-based averaging to mitigate instantaneous measurement volatility.

    For the general user: This analytical operation is analogous to assessing the operational intensity of your
    computing system's primary processor, quantified as a percentage ranging from 0% (dormant state) to 100%
    (maximum utilization capacity).

    Returns:
        float: CPU resource consumption expressed as percentage within 0.0 to 100.0 range. Returns 0.0
              when CPU monitoring capabilities unavailable or measurement operations encounter failures.

    Technical implementation:
    - Leverages psutil framework for cross-platform CPU performance monitoring
    - Quantifies aggregate utilization across all processing cores
    - Provides temporal averaging (typically 0.1-1.0 second intervals) rather than instantaneous measurements
    - Implements graceful error management for permission and compatibility considerations

    Reference materials:
    - psutil technical documentation: https://psutil.readthedocs.io/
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