"""
Contemporary Windows 11 Aesthetic PyQt6 Graphical User Interface Implementation for LookBob

This module establishes a sophisticated graphical user interface framework for LookBob utilizing PyQt6 with advanced
Fluent Design paradigms and Mica/acrylic visual effects. The interface incorporates professional-grade components from
the PyQt-Fluent-Widgets framework and frameless window capabilities to deliver an authentic Windows 11 user experience.

For the general user: Consider this as an evolution from rudimentary control mechanisms to a premium integrated touchscreen
interface. The system now embodies professional application characteristics through fluid animations, intelligent control
systems, and visual enhancements that render object detection operations both analytically rigorous and aesthetically
pleasing.

Phase 2 enhancements include:
    - Enhanced mode toggle with accent colors for improved visual feedback
- Confidence slider for real-time detection threshold adjustment
- CPU usage monitoring in status bar
- Mica/acrylic blur background effects
- Fluent Design widgets with modern styling
- Video playback controls for annotated results
- 150ms fade-in animations for smooth transitions
- Segoe UI Variable font for crisp typography

Key UI features:
- PyQt-Fluent-Widgets integration for modern, accessible components
- PyQt-Frameless-Window for Mica blur and native window effects
    - Enhanced mode with dynamic color theming
- Real-time confidence threshold adjustment
- CPU performance monitoring
- Enhanced animations and visual feedback
- Professional window sizing (1200x780) matching Windows Photos

Technical implementation:
- Built with PyQt6 + PyQt-Fluent-Widgets + PyQt-Frameless-Window
- Implements FluentWindow for consistent theming
- Implements QMainWindow with custom styling for modern Windows 11 aesthetics
- Advanced QPropertyAnimation with custom easing curves
- Signal/slot architecture for responsive UI updates
- Custom widget styling with QSS and Fluent theming

Design inspirations and sources:
- Windows 11 Fluent Design: https://docs.microsoft.com/en-us/windows/apps/design/
    - Modern UI principles: Minimal, functional, future-oriented design
    - Modern accent colors for enhanced visual feedback
- PyQt-Fluent-Widgets: https://github.com/zhiyiYo/PyQt-Fluent-Widgets
- PyQt-Frameless-Window: https://pyqt-frameless-window.readthedocs.io/
"""

import sys
from pathlib import Path
from typing import Optional, List, Dict
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSplitter, QScrollArea, QFrame, QSizePolicy,
    QFileDialog, QProgressBar, QStatusBar, QMessageBox, QSlider, QCheckBox, QSpinBox,
    QStackedWidget
)
from PyQt6.QtCore import (
    Qt, QTimer, QPropertyAnimation, QEasingCurve, QRect, QSize,
    pyqtSignal, QMimeData, QPoint, QSettings
)
from PyQt6.QtGui import (
    QPixmap, QPainter, QBrush, QColor, QFont, QDragEnterEvent,
    QDropEvent, QFontDatabase, QIcon, QPalette, QLinearGradient
)
from qfluentwidgets import (
    PushButton, PrimaryPushButton, ToggleButton, Slider, InfoBar, InfoBarPosition,
    ProgressBar, CardWidget, BodyLabel, StrongBodyLabel, TitleLabel, CheckBox,
    setTheme, Theme, setThemeColor, FluentIcon as FIF
)

# IMPORTANT: Import Qt before FramelessWindow to prevent QWidget error
from PyQt6.QtCore import Qt

from qframelesswindow import FramelessWindow
from utils import numpy_to_pixmap, get_cpu_usage
from constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT, SIDEBAR_WIDTH, MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT,
    CPU_MONITOR_INTERVAL_MS, CONFIDENCE_SLIDER_MIN, CONFIDENCE_SLIDER_MAX, CONFIDENCE_SLIDER_DEFAULT,
    DEFAULT_CONFIDENCE, DEFAULT_VID_STRIDE,
    ACCENT_BLUE, TEXT_PRIMARY, TEXT_SECONDARY, TEXT_TERTIARY,
    BUTTON_ANIMATION_DURATION_MS, FADE_ANIMATION_DURATION_MS, VIEW_TRANSITION_DURATION_MS,
    VIEW_MODE_SPLIT, VIEW_MODE_ORIGINAL, VIEW_MODE_ANNOTATED, VIEW_MODE_DEFAULT,
    MAX_IMAGE_DISPLAY_WIDTH, MAX_IMAGE_DISPLAY_HEIGHT, IMAGE_SCALE_QUALITY
)
import numpy as np


class AnimatedButton(PrimaryPushButton):
    """
    Enhanced Interactive Control Element with PyQt-Fluent-Widgets Integration and Fluid Animation Sequences

    This control element leverages the Fluent Design System with primary button aesthetic specifications and sophisticated
    animation frameworks. It delivers immediate visual communication through dimensional scaling and chromatic transitions
    for an enhanced tactile experience. The control automatically adapts to active theme configurations and maintains
    uniform behavioral characteristics across diverse operating environments.

    For the general user: Consider this as an intelligent control mechanism possessing refined behavioral characteristics.
    It modulates its visual presentation fluidly during cursor interaction, providing unequivocal indication of its
    interactive nature and preparedness for user engagement.

    Principal characteristics:
    - Fluent Design primary control aesthetic with comprehensive theming integration
    - Fluid dimensional scaling sequences during hover interactions (150-millisecond duration)
    - Cubic interpolation curves for naturalistic kinetic perception
    - Automated theme adaptation mechanisms (illuminated/obscured modalities)
    - Uniform behavioral consistency across Windows, macOS, and Linux platforms
    """

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setFixedHeight(40)

        # Animation setup for enhanced interactivity
        self.animation = QPropertyAnimation(self, b"geometry")
        self.animation.setDuration(BUTTON_ANIMATION_DURATION_MS)  # Snappy feel
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)

        self.original_rect = None

    def enterEvent(self, event):
        """Handle mouse enter with smooth scaling and opacity animation."""
        if self.original_rect is None:
            self.original_rect = self.geometry()

        # Subtle scale up on hover (2% increase)
        scaled_rect = QRect(
            self.original_rect.x() - 1,
            self.original_rect.y() - 1,
            self.original_rect.width() + 2,
            self.original_rect.height() + 1
        )

        # Smooth scaling animation
        self.animation.setStartValue(self.geometry())
        self.animation.setEndValue(scaled_rect)
        self.animation.start()

        # Smooth opacity fade-in
        if not hasattr(self, 'opacity_animation'):
            self.opacity_animation = QPropertyAnimation(self, b"windowOpacity")
            self.opacity_animation.setDuration(200)  # Smooth timing
            self.opacity_animation.setEasingCurve(QEasingCurve.Type.InOutSine)

        if hasattr(self, 'opacity_animation') and not self.opacity_animation.state() == QPropertyAnimation.State.Running:
            self.opacity_animation.setStartValue(self.windowOpacity())
            self.opacity_animation.setEndValue(1.0)
            self.opacity_animation.start()

        super().enterEvent(event)

    def leaveEvent(self, event):
        """Handle mouse leave by returning to original size with opacity fade-out."""
        if self.original_rect:
            self.animation.setStartValue(self.geometry())
            self.animation.setEndValue(self.original_rect)
            self.animation.start()

        # Smooth opacity fade-out
        if hasattr(self, 'opacity_animation') and not self.opacity_animation.state() == QPropertyAnimation.State.Running:
            self.opacity_animation.setStartValue(self.windowOpacity())
            self.opacity_animation.setEndValue(0.9)  # Subtle dimming
            self.opacity_animation.start()

        super().leaveEvent(event)


class DropZone(QFrame):
    """
    Interactive Direct Manipulation Interface Element with Comprehensive Visual Communication Protocols

    This widget establishes a designated interaction zone enabling users to transfer files from system file management
    utilities through direct manipulation paradigms. It delivers immediate visual communication to facilitate user
    comprehension of the drag-and-drop operational sequence, rendering file ingestion operations instinctive even for
    individuals unfamiliar with direct manipulation concepts.

    For the general user: Consider this as a specialized "ingestion zone" within the application that illuminates and
    provides unequivocal signals during file dragging operations. Rather than navigating complex button hierarchies,
    you may simply acquire your photographic or videographic content from the computing environment and deposit it
    within this receptive interface region.

    Visual communication capabilities:
    - Modulates appearance during file dragging operations (intermittent boundary becomes continuous, background accentuation)
    - Presents contextual symbolic and textual elements based on interaction state
    - Validates file format compatibility prior to acceptance operations
    - Emits definitive signals upon successful valid file deposition

    The widget exclusively accepts supported media format specifications (static imagery: JPG, PNG, BMP; dynamic sequences: MP4, AVI, MOV, MKV, WMV)
    and delivers immediate diagnostic communication when unsupported format attempts occur.
    """

    fileDropped = pyqtSignal(str)  # Signal emitted when file is dropped

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(100)
        self.setFrameStyle(QFrame.Shape.NoFrame)

        # Layout
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(0, 0, 0, 0)

        # Single drop text - clean and minimal
        self.drop_label = QLabel("Drop")
        self.drop_label.setFont(QFont("Segoe UI", 16, QFont.Weight.Medium))
        self.drop_label.setStyleSheet("color: #cccccc; letter-spacing: 0.5px;")
        self.drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(self.drop_label)
        self.updateStyle(False)

    def updateStyle(self, is_drag_over: bool):
        """Update visual style based on drag state - with professional border."""
        if is_drag_over:
            # Highlight when dragging over
            self.setStyleSheet("""
                DropZone {
                    background-color: rgba(0, 122, 255, 0.08);
                    border: 2px dashed #007aff;
                    border-radius: 8px;
                }
            """)
            self.drop_label.setStyleSheet("color: #007aff; letter-spacing: 0.5px; font-weight: 600;")
        else:
            # Clean default state with professional border
            self.setStyleSheet("""
                DropZone {
                    background-color: transparent;
                    border: 2px dashed rgba(255, 255, 255, 0.2);
                    border-radius: 8px;
                }
            """)
            self.drop_label.setStyleSheet("color: #aaaaaa; letter-spacing: 0.5px; font-weight: 400;")

    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event."""
        if event.mimeData().hasUrls():
            # Check if it's a supported file type
            urls = event.mimeData().urls()
            if urls and len(urls) == 1:
                file_path = urls[0].toLocalFile()
                if self._is_supported_file(file_path):
                    event.acceptProposedAction()
                    self.updateStyle(True)
                    return

        event.ignore()
        self.updateStyle(False)

    def dragLeaveEvent(self, event):
        """Handle drag leave event."""
        self.updateStyle(False)

    def dropEvent(self, event: QDropEvent):
        """Handle file drop event."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and len(urls) == 1:
                file_path = urls[0].toLocalFile()
                if self._is_supported_file(file_path):
                    self.fileDropped.emit(file_path)
                    event.acceptProposedAction()

        self.updateStyle(False)

    def _is_supported_file(self, file_path: str) -> bool:
        """Check if file extension is supported."""
        ext = Path(file_path).suffix.lower()
        supported = {'.jpg', '.jpeg', '.png', '.bmp', '.mp4', '.avi', '.mov', '.mkv', '.wmv'}
        return ext in supported


class ImageView(QScrollArea):
    """Scrollable image view with aspect ratio preservation and responsive sizing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color: #1a1a1a; border: none;")

        # Set size policy for responsive behavior
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Create label for image
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ensure the image label can expand to fill available space
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setWidget(self.image_label)

        # Animation for fade-in
        self.fade_animation = QPropertyAnimation(self.image_label, b"windowOpacity")
        self.fade_animation.setDuration(FADE_ANIMATION_DURATION_MS)
        self.fade_animation.setStartValue(0.0)
        self.fade_animation.setEndValue(1.0)
        self.fade_animation.setEasingCurve(QEasingCurve.Type.OutCubic)

    def setImage(self, pixmap: QPixmap):
        """
        Set image with intelligent scaling and fade animation.
        
        Implements dynamic scaling for ultra-high-resolution images to prevent
        memory issues and ensure smooth display. Images exceeding maximum display
        dimensions are scaled down proportionally while maintaining aspect ratio.
        """
        if pixmap.isNull():
            self.image_label.clear()
            return

        # Apply intelligent scaling for ultra-high-resolution images
        scaled_pixmap = self._scale_pixmap_if_needed(pixmap)
        self.image_label.setPixmap(scaled_pixmap)

        # Start fade animation
        self.fade_animation.stop()
        self.image_label.setWindowOpacity(0.0)
        self.fade_animation.start()

    def _scale_pixmap_if_needed(self, pixmap: QPixmap) -> QPixmap:
        """
        Apply intelligent scaling to ultra-high-resolution images.
        
        This method implements proportional scaling for images that exceed maximum
        display dimensions, preventing excessive memory consumption and ensuring
        responsive UI performance. Scaling preserves aspect ratio and uses high-
        quality transformation algorithms when enabled.
        
        Args:
            pixmap: Original QPixmap to potentially scale
            
        Returns:
            Scaled QPixmap if dimensions exceed limits, otherwise original pixmap
        """
        width = pixmap.width()
        height = pixmap.height()
        
        # Check if scaling is required
        if width <= MAX_IMAGE_DISPLAY_WIDTH and height <= MAX_IMAGE_DISPLAY_HEIGHT:
            return pixmap
        
        # Calculate scaling factor while maintaining aspect ratio
        width_scale = MAX_IMAGE_DISPLAY_WIDTH / width if width > MAX_IMAGE_DISPLAY_WIDTH else 1.0
        height_scale = MAX_IMAGE_DISPLAY_HEIGHT / height if height > MAX_IMAGE_DISPLAY_HEIGHT else 1.0
        scale_factor = min(width_scale, height_scale)
        
        # Calculate new dimensions
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        
        # Apply scaling with quality mode
        transform_mode = Qt.TransformationMode.SmoothTransformation if IMAGE_SCALE_QUALITY else Qt.TransformationMode.FastTransformation
        
        scaled_pixmap = pixmap.scaled(
            new_width,
            new_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            transform_mode
        )
        
        return scaled_pixmap

    def clear(self):
        """Clear the image."""
        self.image_label.clear()


class MainWindow(QMainWindow):  # Temporarily changed from FramelessWindow for testing
    """
    Principal Application Window Implementation with PyQt6 and Fluent Design Integration

    This window architecture implements contemporary Windows 11 aesthetic principles within a QMainWindow framework,
    delivering an enhanced user experience with modern interface design. The implementation provides comprehensive
    theming and responsive controls while maintaining system integration. The interface adapts to user preferences
    through enhanced operational modes for superior visual communication and real-time performance quantification.

    Principal characteristics:
    - QMainWindow-based architecture with custom styling and modern interface design
    - Fluent Design component integration with comprehensive theming framework
    - Enhanced operational mode selector for superior visual communication
    - Confidence threshold modulation interface for adjustable detection sensitivity
    - Real-time central processing unit performance monitoring within status indicators
    - Fluid animation sequences and transitional effects throughout the interface

    For the general user: This window presents a modern Windows application interface with sophisticated
    animations, intelligent controls, and refined aesthetics that facilitate object detection operations
    with both analytical precision and user-friendly interaction.
    """

    # Signals
    loadRequested = pyqtSignal(str)  # file_path
    processRequested = pyqtSignal(float, int, bool, bool, bool)  # confidence, vid_stride, neural_mode, webcam_mode, adaptive_stride
    webcamStopRequested = pyqtSignal()
    exportRequested = pyqtSignal()

    def __init__(self):
        super().__init__()
        # self.setTitleBar(self._create_title_bar())  # Commented out for QMainWindow compatibility
        self.setWindowTitle("LookBob")
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)  # Match Windows Photos app dimensions
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)

        # Initialize theme and styling
        self.neural_mode = False
        self.webcam_active = False
        self.webcam_enabled = False
        self.setup_theme()

        # Initialize settings persistence
        self.settings = QSettings("LookBob", "ViewPreferences")

        # Apply modern UI aesthetics
        self.setup_ui_aesthetics()

        # Initialize UI components
        self.setup_ui()

        # Status tracking
        self.current_file_path = None
        self.is_processing = False
        self.cpu_monitor_timer = QTimer()
        self.cpu_monitor_timer.timeout.connect(self.update_cpu_status)
        # CPU monitoring will be started/stopped based on processing state

        # Set up keyboard shortcuts
        self.setup_keyboard_shortcuts()

        # Set up smooth UI animations
        self.setup_animations()

    def setup_animations(self):
        """Set up smooth animations for UI elements."""
        # Fade in animation for the main content
        self.fade_in_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_in_animation.setDuration(800)
        self.fade_in_animation.setStartValue(0.0)
        self.fade_in_animation.setEndValue(1.0)
        self.fade_in_animation.setEasingCurve(QEasingCurve.Type.InOutCubic)

        # Start fade in after a brief delay
        QTimer.singleShot(200, lambda: self.fade_in_animation.start())


    def setup_keyboard_shortcuts(self):
        """Set up keyboard shortcuts for common actions."""
        from PyQt6.QtGui import QShortcut, QKeySequence

        # Ctrl+O: Open file
        self.open_shortcut = QShortcut(QKeySequence("Ctrl+O"), self)
        self.open_shortcut.activated.connect(self.on_load_clicked)

        # Ctrl+S: Settings
        self.settings_shortcut = QShortcut(QKeySequence("Ctrl+,"), self)
        self.settings_shortcut.activated.connect(self.show_settings_dialog)

        # Ctrl+P: Process
        self.process_shortcut = QShortcut(QKeySequence("Ctrl+P"), self)
        self.process_shortcut.activated.connect(self.on_process_clicked)

        # F1: Help/About
        self.help_shortcut = QShortcut(QKeySequence("F1"), self)
        self.help_shortcut.activated.connect(self.show_help)

        # Ctrl+E: Export
        self.export_shortcut = QShortcut(QKeySequence("Ctrl+E"), self)
        self.export_shortcut.activated.connect(self.on_export_clicked)

        # View Mode Shortcuts
        # Ctrl+1: Switch to Split view
        self.view_split_shortcut = QShortcut(QKeySequence("Ctrl+1"), self)
        self.view_split_shortcut.activated.connect(lambda: self._switch_to_view_mode(VIEW_MODE_SPLIT))

        # Ctrl+2: Switch to Original view
        self.view_original_shortcut = QShortcut(QKeySequence("Ctrl+2"), self)
        self.view_original_shortcut.activated.connect(lambda: self._switch_to_view_mode(VIEW_MODE_ORIGINAL))

        # Ctrl+3: Switch to Annotated view
        self.view_annotated_shortcut = QShortcut(QKeySequence("Ctrl+3"), self)
        self.view_annotated_shortcut.activated.connect(lambda: self._switch_to_view_mode(VIEW_MODE_ANNOTATED))

        # Tab: Cycle through view modes
        self.cycle_view_shortcut = QShortcut(QKeySequence("Tab"), self)
        self.cycle_view_shortcut.activated.connect(self._cycle_view_mode)

    def show_help(self):
        """Show help/about dialog."""
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QTextEdit
        from PyQt6.QtCore import Qt

        dialog = QDialog(self)
        dialog.setWindowTitle("LookBob Help")
        dialog.setFixedSize(500, 400)

        layout = QVBoxLayout(dialog)

        # Title
        title = QLabel("LookBob - Object Detection Assistant")
        title.setStyleSheet("font-size: 16px; font-weight: bold; margin-bottom: 10px;")
        layout.addWidget(title)

        # Help text
        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setPlainText("""
Welcome to LookBob!

SHORTCUTS:
• Ctrl+O: Load file
• Ctrl+P: Process image/video
• Ctrl+E: Export results
• Ctrl+, : Open settings
• F1: Show this help

VIEW MODES:
• LOOKBOB Button: Click to cycle through view modes
• Ctrl+1: Switch to Split view (original + annotated)
• Ctrl+2: Switch to Original view only
• Ctrl+3: Switch to Annotated view only
• Tab: Cycle through all view modes

HOW TO USE:
1. Load an image or video using the Load File button or drag & drop
2. Adjust detection confidence if needed
3. Click Process to run object detection
4. View results in the split view
5. Export annotated results when done

FEATURES:
• Real-time object detection using YOLOv8
• Support for images and videos
• Webcam mode for live detection
• Configurable confidence thresholds
• Export to JSON + images/videos
• Modern Windows 11-style interface

For more information, visit the documentation.
        """)
        layout.addWidget(help_text)

        dialog.exec()

    def _create_title_bar(self):
        """Create a custom title bar for the frameless window."""
        from qframelesswindow import TitleBar

        title_bar = TitleBar(self)
        title_bar.setFixedHeight(48)

        # Add settings button to title bar
        self.settings_button = PushButton("", self, FIF.SETTING)
        self.settings_button.setFixedSize(36, 36)
        self.settings_button.setToolTip("Settings (Ctrl+,)")
        self.settings_button.clicked.connect(self.show_settings_dialog)

        # Add enhanced mode toggle to title bar
        self.neural_mode_toggle = CheckBox("Enhanced Mode", self)
        self.neural_mode_toggle.setChecked(False)
        self.neural_mode_toggle.stateChanged.connect(self.toggle_enhanced_mode)

        title_bar.hBoxLayout.addWidget(self.neural_mode_toggle, 0, Qt.AlignmentFlag.AlignRight)
        title_bar.hBoxLayout.addSpacing(8)
        title_bar.hBoxLayout.addWidget(self.settings_button, 0, Qt.AlignmentFlag.AlignRight)

        return title_bar

    def setup_theme(self):
        """Initialize Fluent Design theme with dark mode and custom colors."""
        # Set dark theme
        setTheme(Theme.DARK)

        # Set custom theme color (accent blue)
        setThemeColor(ACCENT_BLUE)

        # Enable Mica/Acrylic blur effect on Windows
        try:
            from qframelesswindow import WindowsWindowEffect
            self.windowEffect = WindowsWindowEffect(self)
            self.windowEffect.setMicaEffect(self.winId(), isDarkMode=True)
        except ImportError:
            # Fallback if Windows effects not available
            pass

    def setup_ui_aesthetics(self):
        """Apply modern UI aesthetics with styling and typography."""
        from PyQt6.QtGui import QFontDatabase, QFont

        # Switch to Fusion style for cross-platform consistency
        from PyQt6.QtWidgets import QApplication
        QApplication.setStyle('fusion')

        # Load modern system font
        font_path = "assets/fonts/SF-Pro-Display-Regular.ttf"
        font_id = QFontDatabase.addApplicationFont(font_path)
        if font_id != -1:
            font_family = QFontDatabase.applicationFontFamilies(font_id)[0]
            print(f"✓ Loaded custom font: {font_family}")
        else:
            font_family = "Segoe UI Variable"  # Windows fallback
            print(f"⚠ Custom font not found, using system font: {font_family}")

        # Set application-wide modern typography
        app_font = QFont(font_family, 13)  # Clean, modern size
        QApplication.setFont(app_font)

        # Load comprehensive QSS styling
        try:
            with open('styles.qss', 'r', encoding='utf-8') as f:
                self.setStyleSheet(f.read())
            print("✓ Loaded modern UI styling")
        except FileNotFoundError:
            print("⚠ styles.qss file not found, using default styling")
        except Exception as e:
            print(f"⚠ Error loading QSS: {e}")

    def toggle_enhanced_mode(self, state):
        """Toggle enhanced mode for improved visual effects."""
        self.neural_mode = bool(state)

        if self.neural_mode:
            # Enhanced mode colors
            setThemeColor(ACCENT_BLUE)
            self.show_info_bar("Enhanced Mode activated", "Improved visual effects enabled")
        else:
            # Standard theme
            setThemeColor(ACCENT_BLUE)
            self.show_info_bar("Enhanced Mode deactivated", "Standard interface restored")

    def show_settings_dialog(self):
        """Show a professional, high-contrast settings dialog."""
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox, QComboBox, QCheckBox, QSpinBox, QFrame
        from PyQt6.QtCore import Qt
        from qfluentwidgets import PrimaryPushButton, PushButton, SwitchButton, Slider, BodyLabel, TitleLabel

        dialog = QDialog(self)
        dialog.setWindowTitle("LookBob Settings")
        dialog.setFixedSize(520, 620)
        dialog.setModal(True)

        # Set consistent dark background for the dialog
        dialog.setStyleSheet("""
            QDialog {
                background-color: #0f0f0f;
                color: #ffffff;
                border-radius: 12px;
            }
        """)

        # Main layout
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        # Header
        header_layout = QVBoxLayout()
        header_layout.setSpacing(4)

        title = QLabel("Settings")
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title.setStyleSheet("color: #ffffff; letter-spacing: -0.5px;")
        header_layout.addWidget(title)

        subtitle = QLabel("Configure LookBob preferences and detection settings")
        subtitle.setFont(QFont("Segoe UI", 11))
        subtitle.setStyleSheet("color: #cccccc;")
        header_layout.addWidget(subtitle)

        layout.addLayout(header_layout)

        # Separator
        separator1 = QFrame()
        separator1.setFrameShape(QFrame.Shape.HLine)
        separator1.setStyleSheet("color: rgba(255, 255, 255, 0.1);")
        layout.addWidget(separator1)

        # Detection Settings Section
        detection_group = self._create_settings_group("🎯 Detection Settings")

        # Confidence threshold
        confidence_layout = QHBoxLayout()
        confidence_layout.setSpacing(10)

        confidence_label = QLabel("Confidence Threshold")
        confidence_label.setFont(QFont("Segoe UI", 11))
        confidence_label.setStyleSheet("color: #ffffff;")
        confidence_label.setFixedWidth(150)

        self.confidence_spinbox = QSpinBox()
        self.confidence_spinbox.setRange(10, 90)
        self.confidence_spinbox.setValue(int(DEFAULT_CONFIDENCE * 100))
        self.confidence_spinbox.setSuffix("%")
        self.confidence_spinbox.setFixedWidth(70)
        self.confidence_spinbox.setStyleSheet("""
            QSpinBox {
                background-color: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 6px;
                color: #ffffff;
                padding: 4px 8px;
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: rgba(255, 255, 255, 0.1);
                border: none;
                width: 16px;
            }
        """)

        confidence_layout.addWidget(confidence_label)
        confidence_layout.addWidget(self.confidence_spinbox)
        confidence_layout.addStretch()

        detection_group.layout.addLayout(confidence_layout)

        # Video stride
        stride_layout = QHBoxLayout()
        stride_layout.setSpacing(10)

        stride_label = QLabel("Video Frame Stride")
        stride_label.setFont(QFont("Segoe UI", 11))
        stride_label.setStyleSheet("color: #ffffff;")
        stride_label.setFixedWidth(150)

        self.stride_spinbox = QSpinBox()
        self.stride_spinbox.setRange(1, 10)
        self.stride_spinbox.setValue(DEFAULT_VID_STRIDE)
        self.stride_spinbox.setFixedWidth(70)
        self.stride_spinbox.setStyleSheet("""
            QSpinBox {
                background-color: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 6px;
                color: #ffffff;
                padding: 4px 8px;
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: rgba(255, 255, 255, 0.1);
                border: none;
                width: 16px;
            }
        """)

        stride_layout.addWidget(stride_label)
        stride_layout.addWidget(self.stride_spinbox)
        stride_layout.addStretch()

        detection_group.layout.addLayout(stride_layout)

        layout.addWidget(detection_group)

        # Input Settings Section
        input_group = self._create_settings_group("📹 Input Settings")

        # Webcam mode
        webcam_layout = QHBoxLayout()
        webcam_layout.setSpacing(10)

        webcam_label = QLabel("Enable Webcam Mode")
        webcam_label.setFont(QFont("Segoe UI", 11))
        webcam_label.setStyleSheet("color: #ffffff;")
        webcam_label.setFixedWidth(150)

        self.webcam_switch = SwitchButton()
        self.webcam_switch.setChecked(False)
        self.webcam_switch.setToolTip("Enable live object detection from webcam")

        webcam_layout.addWidget(webcam_label)
        webcam_layout.addStretch()
        webcam_layout.addWidget(self.webcam_switch)

        input_group.layout.addLayout(webcam_layout)

        # Adaptive stride
        adaptive_layout = QHBoxLayout()
        adaptive_layout.setSpacing(10)

        adaptive_label = QLabel("Adaptive Frame Skipping")
        adaptive_label.setFont(QFont("Segoe UI", 11))
        adaptive_label.setStyleSheet("color: #ffffff;")
        adaptive_label.setFixedWidth(150)

        self.adaptive_switch = SwitchButton()
        self.adaptive_switch.setChecked(True)
        self.adaptive_switch.setToolTip("Automatically adjust processing speed based on video length")

        adaptive_layout.addWidget(adaptive_label)
        adaptive_layout.addStretch()
        adaptive_layout.addWidget(self.adaptive_switch)

        input_group.layout.addLayout(adaptive_layout)

        layout.addWidget(input_group)

        # Interface Settings Section
        interface_group = self._create_settings_group("🎨 Interface Settings")

        # Theme toggle
        theme_layout = QHBoxLayout()
        theme_layout.setSpacing(10)

        theme_label = QLabel("Dark Theme")
        theme_label.setFont(QFont("Segoe UI", 11))
        theme_label.setStyleSheet("color: #ffffff;")
        theme_label.setFixedWidth(150)

        self.theme_switch = SwitchButton()
        self.theme_switch.setChecked(True)
        self.theme_switch.checkedChanged.connect(self.toggle_theme_setting)

        theme_layout.addWidget(theme_label)
        theme_layout.addStretch()
        theme_layout.addWidget(self.theme_switch)

        interface_group.layout.addLayout(theme_layout)

        # Enhanced effects
        effects_layout = QHBoxLayout()
        effects_layout.setSpacing(10)

        effects_label = QLabel("Enhanced Visual Effects")
        effects_label.setFont(QFont("Segoe UI", 11))
        effects_label.setStyleSheet("color: #ffffff;")
        effects_label.setFixedWidth(150)

        self.enhanced_switch = SwitchButton()
        self.enhanced_switch.setChecked(self.neural_mode)
        self.enhanced_switch.checkedChanged.connect(self.toggle_enhanced_setting)

        effects_layout.addWidget(effects_label)
        effects_layout.addStretch()
        effects_layout.addWidget(self.enhanced_switch)

        interface_group.layout.addLayout(effects_layout)

        layout.addWidget(interface_group)

        # Export Settings Section
        export_group = self._create_settings_group("💾 Export Settings")

        # Output format
        format_layout = QHBoxLayout()
        format_layout.setSpacing(10)

        format_label = QLabel("Default Export Format")
        format_label.setFont(QFont("Segoe UI", 11))
        format_label.setStyleSheet("color: #ffffff;")
        format_label.setFixedWidth(150)

        self.format_combo = QComboBox()
        self.format_combo.addItems(["JSON + Images", "JSON + Video", "Images Only"])
        self.format_combo.setCurrentText("JSON + Images")
        self.format_combo.setFixedWidth(130)
        self.format_combo.setStyleSheet("""
            QComboBox {
                background-color: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 6px;
                color: #ffffff;
                padding: 4px 8px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox::down-arrow {
                image: url(down_arrow.png);
                width: 12px;
                height: 12px;
            }
        """)

        format_layout.addWidget(format_label)
        format_layout.addWidget(self.format_combo)
        format_layout.addStretch()

        export_group.layout.addLayout(format_layout)

        layout.addWidget(export_group)

        # Bottom buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        button_layout.addStretch()

        cancel_btn = PushButton("Cancel")
        cancel_btn.setFixedHeight(36)
        cancel_btn.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        cancel_btn.clicked.connect(dialog.reject)
        cancel_btn.setStyleSheet("""
            PushButton {
                background-color: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 6px;
                color: #ffffff;
                padding: 8px 16px;
            }
            PushButton:hover {
                background-color: rgba(255, 255, 255, 0.12);
            }
        """)

        save_btn = PrimaryPushButton("Save Settings")
        save_btn.setFixedHeight(36)
        save_btn.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        save_btn.clicked.connect(lambda: self.save_settings(dialog))
        save_btn.setStyleSheet("""
            PrimaryPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 rgba(0, 132, 255, 0.95),
                    stop: 1 rgba(0, 108, 224, 0.9));
                border: 1px solid rgba(0, 122, 255, 0.4);
                border-radius: 6px;
                color: #ffffff;
                padding: 8px 16px;
                font-weight: 600;
            }
            PrimaryPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 rgba(10, 142, 255, 1.0),
                    stop: 1 rgba(0, 118, 234, 0.95));
            }
        """)

        button_layout.addWidget(cancel_btn)
        button_layout.addWidget(save_btn)

        layout.addLayout(button_layout)

        dialog.exec()

    def _create_settings_group(self, title):
        """Create a styled settings group container."""
        from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel

        group = QWidget()
        group.setStyleSheet("""
            QWidget {
                background-color: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
            }
        """)

        layout = QVBoxLayout(group)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Group title
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #ffffff; letter-spacing: 0.5px;")
        layout.addWidget(title_label)

        # Store layout reference for adding items
        group.layout = layout
        return group

    def save_settings(self, dialog):
        """Save the settings from the dialog and apply them."""
        # Update detection settings
        new_confidence = self.confidence_spinbox.value() / 100.0
        new_stride = self.stride_spinbox.value()

        # Apply settings (you would typically save these to config)
        print(f"Settings saved: Confidence={new_confidence}, Stride={new_stride}")
        print(f"Theme: {self.theme_switch.isChecked()}")
        print(f"Enhanced Mode: {self.enhanced_switch.isChecked()}")
        print(f"Export Format: {self.format_combo.currentText()}")
        print(f"Adaptive Stride: {self.adaptive_switch.isChecked()}")
        print(f"Webcam Mode: {self.webcam_switch.isChecked()}")

        # For now, just show a success message
        self.show_info_bar("Settings Saved", "Your preferences have been updated")
        dialog.accept()

    def toggle_theme_setting(self, checked):
        """Handle theme toggle in settings."""
        if checked:
            setTheme(Theme.DARK)
            self.show_info_bar("Theme Changed", "Switched to dark theme")
        else:
            setTheme(Theme.LIGHT)
            self.show_info_bar("Theme Changed", "Switched to light theme")

    def toggle_enhanced_setting(self, checked):
        """Handle enhanced mode toggle in settings."""
        self.neural_mode_toggle.setChecked(checked)
        self.toggle_enhanced_mode(checked)

    def toggle_webcam_setting(self, checked):
        """Handle webcam mode toggle in settings."""
        # Store the webcam setting for when processing starts
        self.webcam_enabled = bool(checked)
        # Show confirmation
        status = "enabled" if checked else "disabled"
        self.show_info_bar("Webcam Mode", f"Webcam mode {status}")

    def toggle_sidebar(self):
        """Toggle sidebar collapse/expand."""
        if self.sidebar_collapsed:
            # Expand sidebar
            self.splitter.setSizes([self.original_sidebar_width, self.splitter.width() - self.original_sidebar_width])
            self.sidebar_toggle.setIcon(FIF.MENU)
            self.sidebar_toggle.setToolTip("Collapse Sidebar")
            self.sidebar_collapsed = False
        else:
            # Collapse sidebar
            self.splitter.setSizes([60, self.splitter.width() - 60])  # Minimal width for toggle button
            self.sidebar_toggle.setIcon(FIF.CARE_RIGHT_SOLID)
            self.sidebar_toggle.setToolTip("Expand Sidebar")
            self.sidebar_collapsed = True


    def show_info_bar(self, title: str, content: str):
        """Show an information bar with Fluent Design styling."""
        InfoBar.success(
            title=title,
            content=content,
            orient=InfoBarPosition.TOP,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=2000,
            parent=self
        )

    def setup_ui(self):
        """Set up the main UI layout with Fluent Design components."""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main horizontal layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Create splitter for resizable panels
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(self.splitter)

        # Left sidebar (enhanced with controls)
        self.setup_sidebar()

        # Right content area (split view)
        self.setup_content_area()

        # Configure splitter after widgets are added
        self.splitter.setCollapsible(0, True)  # Allow sidebar to collapse
        self.splitter.setStretchFactor(1, 1)  # Content area expands

        # Status bar with CPU monitoring
        self.setup_status_bar()

        # Set initial splitter proportions
        self.splitter.setSizes([SIDEBAR_WIDTH, WINDOW_WIDTH - SIDEBAR_WIDTH])

        # Store original sidebar width for toggle functionality
        self.sidebar_collapsed = False
        self.original_sidebar_width = SIDEBAR_WIDTH

    def setup_sidebar(self):
        """Create a clean, compact sidebar for object detection."""
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(60)
        sidebar.setMaximumWidth(SIDEBAR_WIDTH)

        # Main layout with tight spacing
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 14, 12, 14)
        layout.setSpacing(10)

        # ==================== RETRO HEADER ====================
        # Create a retro gaming-style title container
        title_container = QWidget()
        title_container.setFixedHeight(50)  # Make it taller for impact
        title_container.setStyleSheet("""
            QWidget {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 rgba(0, 122, 255, 0.2),
                    stop: 0.5 rgba(0, 132, 255, 0.4),
                    stop: 1 rgba(0, 108, 224, 0.2)
                );
                border: 2px solid rgba(0, 122, 255, 0.5);
                border-radius: 8px;
                margin-bottom: 8px;
            }
        """)

        title_layout = QVBoxLayout(title_container)
        title_layout.setContentsMargins(8, 8, 8, 8)
        title_layout.setSpacing(0)

        # Main title - clickable view mode toggle (pixelated retro style)
        self.app_title = AnimatedButton("LOOKBOB")
        self.app_title.setFont(QFont("Courier New", 16, QFont.Weight.Bold))  # Monospace for pixelated feel
        self.app_title.setStyleSheet("""
            AnimatedButton {
                color: #007aff;
                background-color: rgba(0, 0, 0, 0.7);
                padding: 6px 12px;
                border: 1px solid #007aff;
                border-radius: 3px;
                letter-spacing: 2px;  /* Pixelated spacing */
                text-align: center;
                font-weight: bold;
            }
            AnimatedButton:hover {
                background-color: rgba(0, 122, 255, 0.2);
                border-color: #0099ff;
            }
            AnimatedButton:pressed {
                background-color: rgba(0, 122, 255, 0.4);
            }
        """)
        self.app_title.clicked.connect(self._cycle_view_mode_from_title)
        self._update_title_display()

        title_layout.addWidget(self.app_title)
        layout.addWidget(title_container)

        layout.addWidget(self._create_separator())

        # ==================== INPUT SECTION ====================
        input_section = self._create_section("INPUT")
        layout.addLayout(input_section)

        # Load file button - consistent sizing
        self.load_button = AnimatedButton("Load File")
        self.load_button.setIcon(FIF.FOLDER)
        self.load_button.setFixedHeight(36)
        self.load_button.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        self.load_button.clicked.connect(self.on_load_clicked)
        self.load_button.setToolTip("Load image or video (Ctrl+O)")
        layout.addWidget(self.load_button)

        # Drop zone - smaller
        self.drop_zone = DropZone()
        self.drop_zone.fileDropped.connect(self.on_file_dropped)
        self.drop_zone.setFixedHeight(60)
        layout.addWidget(self.drop_zone)

        layout.addWidget(self._create_separator())

        # ==================== DETECTION SECTION ====================
        detection_section = self._create_section("DETECTION")
        layout.addLayout(detection_section)

        # Confidence control - compact
        confidence_layout = QHBoxLayout()
        confidence_layout.setSpacing(6)

        confidence_label = QLabel("Confidence")
        confidence_label.setFont(QFont("Segoe UI", 9))
        confidence_label.setStyleSheet("color: #cccccc;")

        self.confidence_display = QLabel(f"{int(DEFAULT_CONFIDENCE * 100)}%")
        self.confidence_display.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
        self.confidence_display.setStyleSheet("color: #007aff; font-weight: 600;")

        confidence_layout.addWidget(confidence_label)
        confidence_layout.addStretch()
        confidence_layout.addWidget(self.confidence_display)

        layout.addLayout(confidence_layout)

        # Slider - compact
        self.confidence_slider = Slider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(CONFIDENCE_SLIDER_MIN, CONFIDENCE_SLIDER_MAX)
        self.confidence_slider.setValue(CONFIDENCE_SLIDER_DEFAULT)
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)
        self.confidence_slider.setFixedHeight(20)
        layout.addWidget(self.confidence_slider)


        # Process button - primary action, consistent sizing
        self.process_button = PrimaryPushButton("Process")
        self.process_button.setIcon(FIF.PLAY)
        self.process_button.setFixedHeight(36)
        self.process_button.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        self.process_button.clicked.connect(self.on_process_clicked)
        self.process_button.setEnabled(False)
        layout.addWidget(self.process_button)

        layout.addWidget(self._create_separator())

        # ==================== ACTIONS SECTION ====================
        actions_section = self._create_section("ACTIONS")
        layout.addLayout(actions_section)

        # Export button - consistent sizing
        self.export_button = PushButton("Export")
        self.export_button.setIcon(FIF.SAVE)
        self.export_button.setFixedHeight(36)
        self.export_button.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        self.export_button.clicked.connect(self.on_export_clicked)
        self.export_button.setEnabled(False)
        self.export_button.setToolTip("Export annotated results (Ctrl+E)")
        layout.addWidget(self.export_button)

        # Settings button - consistent sizing
        self.settings_button = PushButton("Settings")
        self.settings_button.setIcon(FIF.SETTING)
        self.settings_button.setFixedHeight(36)
        self.settings_button.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        self.settings_button.clicked.connect(self.show_settings_dialog)
        self.settings_button.setToolTip("Configure settings (Ctrl+,)")
        layout.addWidget(self.settings_button)

        # Add stretch to fill remaining space cleanly
        layout.addStretch()

        self.splitter.addWidget(sidebar)

    def _create_separator(self):
        """Create a subtle separator line like Apple interfaces."""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Plain)
        separator.setStyleSheet("color: rgba(255, 255, 255, 0.1); margin: 8px 0px;")
        separator.setFixedHeight(1)
        return separator

    def _create_sidebar_group(self, title):
        """Create a clean grouped section like Apple interfaces."""
        group = QWidget()
        group.layout = QVBoxLayout(group)
        group.layout.setContentsMargins(0, 0, 0, 0)
        group.layout.setSpacing(12)

        # Section title
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Medium))
        title_label.setStyleSheet("color: #aaaaaa; letter-spacing: 0.5px; margin-bottom: 4px;")
        group.layout.addWidget(title_label)

        return group

    def _create_section(self, title, icon=None):
        """Create a section header like Apple interfaces - clean and minimal."""
        section_layout = QHBoxLayout()
        section_layout.setSpacing(6)

        # Optional icon
        if icon:
            icon_label = QLabel()
            icon_label.setFixedSize(12, 12)
            icon_label.setStyleSheet("color: #888888;")
            section_layout.addWidget(icon_label)

        section_title = QLabel(title)
        section_title.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        section_title.setStyleSheet("""
            color: #888888;
            letter-spacing: 1.0px;
            text-transform: uppercase;
        """)
        section_layout.addWidget(section_title)
        section_layout.addStretch()

        # Wrap in vertical layout for proper spacing
        wrapper_layout = QVBoxLayout()
        wrapper_layout.setSpacing(8)
        wrapper_layout.addLayout(section_layout)
        
        return wrapper_layout

    # BACKUP: Original setup_content_area method (commented out for backup)
    # def setup_content_area(self):
    #     """Set up the main content area with split view."""
    #     content_widget = QWidget()
    #     # Ensure content widget can expand to fill available space
    #     content_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    #     content_layout = QHBoxLayout(content_widget)
    #     content_layout.setContentsMargins(0, 0, 0, 0)

    #     # Create vertical splitter for original vs annotated
    #     content_splitter = QSplitter(Qt.Orientation.Horizontal)

    #     # Original image view
    #     original_group = QWidget()
    #     # Ensure group widgets can expand
    #     original_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    #     original_layout = QVBoxLayout(original_group)
    #     original_layout.setContentsMargins(16, 16, 16, 16)

    #     original_title = QLabel("Original")
    #     original_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Medium))
    #     original_title.setStyleSheet("color: #cccccc; margin-bottom: 5px;")
    #     original_layout.addWidget(original_title)

    #     self.original_view = ImageView()
    #     self.original_view.setObjectName("original_view")  # For QSS styling
    #     original_layout.addWidget(self.original_view)

    #     # Annotated image view
    #     annotated_group = QWidget()
    #     # Ensure group widgets can expand
    #     annotated_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    #     annotated_layout = QVBoxLayout(annotated_group)
    #     annotated_layout.setContentsMargins(16, 16, 16, 16)

    #     annotated_title = QLabel("Annotated")
    #     annotated_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Medium))
    #     annotated_title.setStyleSheet("color: #cccccc; margin-bottom: 5px;")
    #     annotated_layout.addWidget(annotated_title)

    #     self.annotated_view = ImageView()
    #     self.annotated_view.setObjectName("annotated_view")  # For QSS styling
    #     annotated_layout.addWidget(self.annotated_view)

    #     content_splitter.addWidget(original_group)
    #     content_splitter.addWidget(annotated_group)

    #     # Set equal stretch factors for responsive resizing
    #     content_splitter.setStretchFactor(0, 1)  # Original view
    #     content_splitter.setStretchFactor(1, 1)  # Annotated view

    #     # Set initial sizes (will be overridden by stretch factors during resize)
    #     content_splitter.setSizes([440, 440])

    #     content_layout.addWidget(content_splitter)
    #     self.splitter.addWidget(content_widget)

    #     # Set stretch factors for main splitter (sidebar vs content)
    #     self.splitter.setStretchFactor(0, 0)  # Sidebar: fixed width, no stretching
    #     self.splitter.setStretchFactor(1, 1)  # Content: expands to fill remaining space

    def setup_content_area(self):
        """Set up the main content area with stacked view modes."""
        # Create container
        content_widget = QWidget()
        content_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # Create stacked widget for view switching
        self.content_stack = QStackedWidget()

        # View 0: Split view (current implementation)
        self.split_view_widget = self._create_split_view()

        # View 1: Original-only view
        self.original_only_widget = self._create_single_view("Original", "original")

        # View 2: Annotated-only view
        self.annotated_only_widget = self._create_single_view("Annotated", "annotated")

        self.content_stack.addWidget(self.split_view_widget)
        self.content_stack.addWidget(self.original_only_widget)
        self.content_stack.addWidget(self.annotated_only_widget)

        content_layout.addWidget(self.content_stack)
        self.splitter.addWidget(content_widget)

        # Configure splitter
        self.splitter.setStretchFactor(0, 0)  # Sidebar fixed
        self.splitter.setStretchFactor(1, 1)  # Content expands

        # Store view mode state
        self.current_view_mode = VIEW_MODE_DEFAULT

    def _create_split_view(self) -> QWidget:
        """Create the original split view layout (existing implementation)."""
        split_container = QWidget()
        split_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        split_layout = QHBoxLayout(split_container)
        split_layout.setContentsMargins(0, 0, 0, 0)

        # Create horizontal splitter
        content_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Original view group
        original_group = QWidget()
        original_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        original_layout = QVBoxLayout(original_group)
        original_layout.setContentsMargins(16, 16, 16, 16)

        original_title = QLabel("Original")
        original_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Medium))
        original_title.setStyleSheet("color: #cccccc; margin-bottom: 5px;")
        original_layout.addWidget(original_title)

        self.original_view = ImageView()
        self.original_view.setObjectName("original_view")
        original_layout.addWidget(self.original_view)

        # Annotated view group
        annotated_group = QWidget()
        annotated_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        annotated_layout = QVBoxLayout(annotated_group)
        annotated_layout.setContentsMargins(16, 16, 16, 16)

        annotated_title = QLabel("Annotated")
        annotated_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Medium))
        annotated_title.setStyleSheet("color: #cccccc; margin-bottom: 5px;")
        annotated_layout.addWidget(annotated_title)

        self.annotated_view = ImageView()
        self.annotated_view.setObjectName("annotated_view")
        annotated_layout.addWidget(self.annotated_view)

        content_splitter.addWidget(original_group)
        content_splitter.addWidget(annotated_group)
        content_splitter.setStretchFactor(0, 1)
        content_splitter.setStretchFactor(1, 1)
        content_splitter.setSizes([440, 440])

        split_layout.addWidget(content_splitter)
        return split_container

    def _create_single_view(self, title: str, view_type: str) -> QWidget:
        """Create a single-image view container with header."""
        container = QWidget()
        container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)

        # Header with view title
        header = QLabel(f"{title} View")
        header.setFont(QFont("Segoe UI", 14, QFont.Weight.Medium))
        header.setStyleSheet("color: #ffffff; margin-bottom: 10px;")
        layout.addWidget(header)

        # Image view
        image_view = ImageView()
        image_view.setObjectName(f"{view_type}_single_view")
        layout.addWidget(image_view, stretch=1)

        # Store reference based on type
        if view_type == "original":
            self.original_single_view = image_view
        else:
            self.annotated_single_view = image_view

        return container

    def _on_view_mode_changed(self, route_key: str):
        """Handle view mode change from segmented control."""
        if route_key == self.current_view_mode:
            return  # No change needed

        # Determine target index
        view_indices = {
            VIEW_MODE_SPLIT: 0,
            VIEW_MODE_ORIGINAL: 1,
            VIEW_MODE_ANNOTATED: 2
        }

        target_index = view_indices.get(route_key, 0)
        current_index = self.content_stack.currentIndex()

        # Sync images to target view (lazy loading)
        self._sync_images_to_view(route_key)

        # Animate transition
        self._animate_view_transition(current_index, target_index)

        # Update state
        self.current_view_mode = route_key

        # Accessibility: Announce change
        self.setAccessibleName(f"View mode changed to {route_key}")

        # Update title display
        self._update_title_display()

        # Visual feedback
        self.show_info_bar("View Mode", f"Switched to {route_key.capitalize()} view")

    def _sync_images_to_view(self, view_mode: str):
        """Synchronize current images to the target view."""
        if view_mode == VIEW_MODE_SPLIT:
            # Already synced in set_original_image() and set_annotated_image()
            pass
        elif view_mode == VIEW_MODE_ORIGINAL:
            # Copy original pixmap to single view
            if self.original_view.image_label.pixmap():
                self.original_single_view.setImage(self.original_view.image_label.pixmap())
        elif view_mode == VIEW_MODE_ANNOTATED:
            # Copy annotated pixmap to single view
            if self.annotated_view.image_label.pixmap():
                self.annotated_single_view.setImage(self.annotated_view.image_label.pixmap())

    def _animate_view_transition(self, from_index: int, to_index: int):
        """Smooth crossfade animation between views."""
        from PyQt6.QtWidgets import QGraphicsOpacityEffect

        # Get target widget
        to_widget = self.content_stack.widget(to_index)

        # Apply opacity effect
        opacity_effect = QGraphicsOpacityEffect()
        to_widget.setGraphicsEffect(opacity_effect)

        # Create animation
        self.view_transition_anim = QPropertyAnimation(opacity_effect, b"opacity")
        self.view_transition_anim.setDuration(VIEW_TRANSITION_DURATION_MS)
        self.view_transition_anim.setStartValue(0.0)
        self.view_transition_anim.setEndValue(1.0)
        self.view_transition_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        # Switch immediately, then fade in
        self.content_stack.setCurrentIndex(to_index)
        self.view_transition_anim.start()

    def _switch_to_view_mode(self, mode: str):
        """Switch directly to a specific view mode via keyboard shortcut."""
        # Only allow switching after processing has completed
        if not hasattr(self, 'current_view_mode'):
            return

        # Trigger the view mode change
        self._on_view_mode_changed(mode)

    def _cycle_view_mode(self):
        """Cycle through view modes via Tab key."""
        # Only allow cycling after processing has completed
        if not hasattr(self, 'current_view_mode'):
            return

        # Cycle through modes: Split → Original → Annotated → Split
        modes = [VIEW_MODE_SPLIT, VIEW_MODE_ORIGINAL, VIEW_MODE_ANNOTATED]
        current_mode = self.current_view_mode
        current_index = modes.index(current_mode) if current_mode in modes else 0
        next_mode = modes[(current_index + 1) % len(modes)]

        # Trigger the view mode change
        self._on_view_mode_changed(next_mode)

    def _cycle_view_mode_from_title(self):
        """Cycle through view modes when title is clicked (alias for _cycle_view_mode)."""
        self._cycle_view_mode()

    def _update_title_display(self):
        """Update the title display (kept for consistency, always shows LOOKBOB)."""
        if hasattr(self, 'app_title'):
            self.app_title.setText("LOOKBOB")
            self.app_title.setToolTip("Click to cycle through view modes")

    def closeEvent(self, event):
        """Save user preferences when application closes."""
        # Save current view mode preference
        if hasattr(self, 'current_view_mode'):
            self.settings.setValue("view_mode", self.current_view_mode)

        # Save window geometry
        self.settings.setValue("window_geometry", self.saveGeometry())
        self.settings.setValue("window_state", self.saveState())

        # Accept the close event
        event.accept()

    def showEvent(self, event):
        """Restore user preferences when application starts."""
        # Restore window geometry
        geometry = self.settings.value("window_geometry")
        if geometry:
            self.restoreGeometry(geometry)

        state = self.settings.value("window_state")
        if state:
            self.restoreState(state)

        # Restore last view mode (will be applied after processing)
        saved_mode = self.settings.value("view_mode", VIEW_MODE_DEFAULT)
        self.saved_view_mode = saved_mode

        event.accept()

    def setup_status_bar(self):
        """Set up the enhanced status bar with modern progress indicators and system monitoring."""
        from qfluentwidgets import ProgressBar

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        # Status label with enhanced styling
        self.status_label = QLabel("Ready")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setStyleSheet("color: #ffffff; padding: 2px 8px;")
        self.status_bar.addWidget(self.status_label)

        # Consolidated system info label
        self.system_info_label = QLabel("CPU: --% | MEM: --%")
        self.system_info_label.setFont(QFont("Segoe UI", 9))
        self.system_info_label.setStyleSheet("color: #cccccc; margin-left: 20px; padding: 2px 8px; background-color: rgba(255,255,255,0.05); border-radius: 4px;")
        self.status_bar.addWidget(self.system_info_label)

        # Modern progress bar using Fluent widgets
        self.progress_bar = ProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(300)
        self.progress_bar.setFixedHeight(16)
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Processing start time for time tracking
        self.processing_start_time = None

    def on_file_dropped(self, file_path: str):
        """Handle file drop event."""
        self.load_file(file_path)

    def on_load_clicked(self):
        """Handle load button click."""
        file_dialog = QFileDialog()
        file_dialog.setNameFilter("Images (*.jpg *.jpeg *.png *.bmp);;Videos (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if file_dialog.exec():
            selected_files = file_dialog.selectedFiles()
            if selected_files:
                self.load_file(selected_files[0])

    def load_file(self, file_path: str):
        """Load and display a media file with validation."""
        # Input validation
        if not file_path or not isinstance(file_path, str):
            self.show_error("Invalid file path provided")
            return

        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            self.show_error("File does not exist")
            return

        if not file_path_obj.is_file():
            self.show_error("Selected path is not a file")
            return

        # Check file extension (basic validation)
        ext = file_path_obj.suffix.lower()
        supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.mp4', '.avi', '.mov', '.mkv', '.wmv'}
        if ext not in supported_exts:
            self.show_error(f"Unsupported file format: {ext}")
            return

        # Check file size (prevent loading extremely large files)
        try:
            file_size_mb = file_path_obj.stat().st_size / (1024 * 1024)
            max_size_mb = 2000 if ext in {'.mp4', '.avi', '.mov', '.mkv', '.wmv'} else 100
            if file_size_mb > max_size_mb:
                self.show_error(f"File too large ({file_size_mb:.1f}MB). Maximum allowed: {max_size_mb}MB")
                return
        except Exception:
            pass  # Continue if we can't check file size

        self.current_file_path = str(file_path_obj)

        # Update status
        file_name = file_path_obj.name
        self.status_label.setText(f"Loaded: {file_name}")

        # File loaded successfully

        # For now, just show file path - actual image loading will be handled by processor
        # This will be connected to the processor in main.py

        # Enable process button
        self.process_button.setEnabled(True)

        # Emit signal
        self.loadRequested.emit(str(file_path_obj))

    def on_confidence_changed(self, value):
        """Handle confidence slider value change."""
        # Update display label
        if hasattr(self, 'confidence_display'):
            self.confidence_display.setText(f"{value}%")

    def update_cpu_status(self):
        """Update consolidated system info in status bar."""
        try:
            cpu_usage = get_cpu_usage()

            # Get memory usage
            import psutil
            memory = psutil.virtual_memory()
            memory_usage = memory.percent

            if hasattr(self, 'system_info_label'):
                self.system_info_label.setText(f"CPU: {cpu_usage:.1f}% | MEM: {memory_usage:.1f}%")

        except Exception:
            if hasattr(self, 'system_info_label'):
                self.system_info_label.setText("CPU: --% | MEM: --%")

    def on_process_clicked(self):
        """Handle process button click with enhanced progress tracking."""
        confidence = self.confidence_slider.value() / 100.0
        vid_stride = 3  # Could make this configurable in future
        adaptive_stride = False  # TODO: Get from settings when implemented

        # Start timing and show progress
        import time
        self.processing_start_time = time.perf_counter()
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Initializing processing...")
        webcam_mode = self.is_webcam_mode()

        if webcam_mode:
            if not self.webcam_active:
                # Start webcam processing
                self.webcam_active = True
                self.process_button.setText("🛑 Stop Webcam")
                self.set_processing_state(True)
                self.processRequested.emit(confidence, vid_stride, self.neural_mode, True, adaptive_stride)
            else:
                # Request webcam stop
                self.webcam_active = False
                self.process_button.setText("Start Webcam")
                self.webcamStopRequested.emit()
        else:
            if not self.current_file_path:
                return

            self.set_processing_state(True)
            self.processRequested.emit(confidence, vid_stride, self.neural_mode, False, adaptive_stride)

    def on_export_clicked(self):
        """Handle export button click."""
        self.exportRequested.emit()

    def set_processing_state(self, is_processing: bool):
        """Update UI state during processing."""
        self.is_processing = is_processing

        if is_processing:
            self.status_label.setText("Processing...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # Indeterminate progress
            if self.is_webcam_mode():
                self.process_button.setEnabled(True)
            else:
                self.process_button.setEnabled(False)
            self.export_button.setEnabled(False)
            # Start CPU monitoring during processing
            if hasattr(self, 'cpu_monitor_timer'):
                self.cpu_monitor_timer.start(CPU_MONITOR_INTERVAL_MS)
        else:
            self.progress_bar.setVisible(False)
            self.process_button.setEnabled(True)
            if self.is_webcam_mode():
                self.process_button.setText("Start Webcam")
                self.webcam_active = False
                self.export_button.setEnabled(False)
            elif self.current_file_path:
                self.export_button.setEnabled(True)
                self.process_button.setText("Process")
            else:
                self.export_button.setEnabled(False)
            # Stop CPU monitoring when not processing
            if hasattr(self, 'cpu_monitor_timer'):
                self.cpu_monitor_timer.stop()

    def update_detection_count(self, count: int):
        """Update status with detection count."""
        # Update status bar only
        if count > 0:
            self.status_label.setText(f"{count} object{'s' if count != 1 else ''} detected")
        else:
            self.status_label.setText("No objects detected")

    def show_error(self, message: str):
        """Show error message dialog."""
        QMessageBox.critical(self, "Error", message)

    def show_success(self, message: str):
        """Show success message."""
        # Hide progress bar
        if hasattr(self, 'progress_bar'):
            self.progress_bar.setVisible(False)

        # Show success message
        self.status_label.setText(message)
        self.processing_start_time = None

        # Auto-clear after 4 seconds
        QTimer.singleShot(4000, lambda: self.reset_status())

    def reset_status(self):
        """Reset status bar to ready state."""
        self.status_label.setText("Ready")
        if hasattr(self, 'progress_bar'):
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)

    def set_original_image(self, pixmap: QPixmap):
        """Set the original image view(s) based on current mode."""
        # Always update split view
        self.original_view.setImage(pixmap)

        # Update single view if in original mode
        if hasattr(self, 'current_view_mode') and self.current_view_mode == VIEW_MODE_ORIGINAL:
            self.original_single_view.setImage(pixmap)

    def set_annotated_image(self, pixmap: QPixmap):
        """Set the annotated image view(s) based on current mode."""
        # Always update split view
        self.annotated_view.setImage(pixmap)

        # Update single view if in annotated mode
        if hasattr(self, 'current_view_mode') and self.current_view_mode == VIEW_MODE_ANNOTATED:
            self.annotated_single_view.setImage(pixmap)

        # Enable view mode cycling after first successful processing
        # The title button is now always available, but view cycling only works after processing

        # Apply saved view mode preference if available
        if hasattr(self, 'saved_view_mode') and self.saved_view_mode != VIEW_MODE_DEFAULT:
            self._on_view_mode_changed(self.saved_view_mode)
            self.saved_view_mode = None  # Clear after applying

    def clear_images(self):
        """Clear all image views and reset view mode state."""
        # Clear split view images
        self.original_view.clear()
        self.annotated_view.clear()

        # Clear single view images
        if hasattr(self, 'original_single_view'):
            self.original_single_view.clear()
        if hasattr(self, 'annotated_single_view'):
            self.annotated_single_view.clear()

        # Reset view mode to split (default)
        self.current_view_mode = VIEW_MODE_DEFAULT

        # Update title display
        self._update_title_display()

    def on_webcam_toggled(self, state: int):
        """Handle webcam mode toggle."""
        is_checked = bool(state)

        # Reset state
        self.webcam_active = False
        self.current_file_path = None

        # Update UI elements
        self.drop_zone.setEnabled(not is_checked)
        self.load_button.setEnabled(not is_checked)

        if is_checked:
            self.process_button.setText("Start Webcam")
            self.process_button.setEnabled(True)
            self.export_button.setEnabled(False)
        else:
            self.process_button.setText("Process")
            self.export_button.setEnabled(bool(self.current_file_path))
            # If toggled off during streaming, request stop
            if self.webcam_active:
                self.webcam_active = False
                self.webcamStopRequested.emit()

    def is_webcam_mode(self) -> bool:
        """Return True if webcam mode is enabled."""
        return self.webcam_enabled

    def on_webcam_finished(self):
        """Reset UI state when webcam processing stops."""
        if self.is_webcam_mode():
            self.process_button.setText("Start Webcam")
            self.webcam_active = False
        else:
            self.process_button.setText("Process")
    
