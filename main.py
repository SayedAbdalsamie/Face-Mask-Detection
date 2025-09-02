#!/usr/bin/env python3
"""
YOLOv5 Mask Detection Desktop App
Main application entry point with PyQt5 GUI
"""

import sys
import os
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QCheckBox,
    QStatusBar,
    QGroupBox,
    QGridLayout,
    QMessageBox,
    QAction,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5 import uic
import cv2
import numpy as np

from video_worker import VideoWorker
from yolo_infer import YOLOInference


class MainWindow(QMainWindow):
    """Main application window for YOLOv5 mask detection"""

    def __init__(self):
        super().__init__()
        self.video_worker = None
        self.video_thread = None
        self.yolo_model = None
        self.is_camera_running = False

        # Load UI from XML file
        self.load_ui()

        # Initialize YOLO model
        self.init_yolo_model()

        # Setup connections
        self.setup_connections()

        # Status update timer
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_status)
        self.status_timer.start(1000)  # Update every second

    def load_ui(self):
        """Load UI from XML file"""
        try:
            # Load the UI file
            uic.loadUi("main_window.ui", self)

            # Set window properties
            self.setWindowTitle("YOLOv5 Mask Detection")
            self.setGeometry(100, 100, 1200, 800)

            # Set fonts
            font = QFont()
            font.setPointSize(10)
            self.setFont(font)

            # Initialize status bar
            self.statusbar.showMessage("Ready")

            print("UI loaded successfully from main_window.ui")

        except Exception as e:
            print(f"Error loading UI file: {e}")
            # Fallback to programmatic UI creation
            self.create_fallback_ui()

    def create_fallback_ui(self):
        """Create UI programmatically as fallback"""
        print("Creating fallback UI programmatically")

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QHBoxLayout(central_widget)

        # Video display area
        video_group = QGroupBox("Video Stream")
        video_layout = QVBoxLayout(video_group)

        self.videoLabel = QLabel()
        self.videoLabel.setMinimumSize(800, 600)
        self.videoLabel.setAlignment(Qt.AlignCenter)
        self.videoLabel.setStyleSheet(
            "QLabel { background-color: black; border: 2px solid gray; }"
        )
        self.videoLabel.setText("Click 'Start Camera' to begin laptop camera detection")
        video_layout.addWidget(self.videoLabel)

        main_layout.addWidget(video_group, stretch=2)

        # Controls panel
        controls_group = QGroupBox("Controls")
        controls_layout = QVBoxLayout(controls_group)

        # Camera controls
        camera_group = QGroupBox("Camera")
        camera_layout = QGridLayout(camera_group)

        self.startButton = QPushButton("Start Camera")
        self.startButton.setMinimumHeight(40)
        camera_layout.addWidget(self.startButton, 0, 0)

        self.stopButton = QPushButton("Stop Camera")
        self.stopButton.setMinimumHeight(40)
        self.stopButton.setEnabled(False)
        camera_layout.addWidget(self.stopButton, 0, 1)

        camera_layout.addWidget(QLabel("Camera Index:"), 1, 0)
        self.cameraIndexSpin = QSpinBox()
        self.cameraIndexSpin.setRange(0, 10)
        self.cameraIndexSpin.setValue(0)
        camera_layout.addWidget(self.cameraIndexSpin, 1, 1)

        controls_layout.addWidget(camera_group)

        # Detection settings
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QGridLayout(detection_group)

        detection_layout.addWidget(QLabel("Confidence Threshold:"), 0, 0)
        self.confidenceSlider = QSlider(Qt.Horizontal)
        self.confidenceSlider.setRange(10, 90)
        self.confidenceSlider.setValue(50)
        self.confidenceSlider.setTickPosition(QSlider.TicksBelow)
        self.confidenceSlider.setTickInterval(10)
        detection_layout.addWidget(self.confidenceSlider, 0, 1)

        self.confidenceValueLabel = QLabel("0.50")
        self.confidenceValueLabel.setAlignment(Qt.AlignCenter)
        detection_layout.addWidget(self.confidenceValueLabel, 0, 2)

        self.beepCheckbox = QCheckBox("Beep on 'without_mask' detection")
        self.beepCheckbox.setChecked(True)
        detection_layout.addWidget(self.beepCheckbox, 1, 0, 1, 3)

        controls_layout.addWidget(detection_group)

        # Prediction Stabilization settings
        stabilization_group = QGroupBox("Prediction Stabilization")
        stabilization_layout = QGridLayout(stabilization_group)

        stabilization_layout.addWidget(QLabel("History Size:"), 0, 0)
        self.historySizeSlider = QSlider(Qt.Horizontal)
        self.historySizeSlider.setRange(3, 15)
        self.historySizeSlider.setValue(5)
        self.historySizeSlider.setTickPosition(QSlider.TicksBelow)
        self.historySizeSlider.setTickInterval(2)
        stabilization_layout.addWidget(self.historySizeSlider, 0, 1)

        self.historySizeLabel = QLabel("5")
        self.historySizeLabel.setAlignment(Qt.AlignCenter)
        stabilization_layout.addWidget(self.historySizeLabel, 0, 2)

        self.stabilizationCheckbox = QCheckBox("Enable Prediction Stabilization")
        self.stabilizationCheckbox.setChecked(True)
        stabilization_layout.addWidget(self.stabilizationCheckbox, 1, 0, 1, 3)

        self.clearHistoryButton = QPushButton("Clear History")
        self.clearHistoryButton.setMinimumHeight(30)
        stabilization_layout.addWidget(self.clearHistoryButton, 2, 0, 1, 3)

        controls_layout.addWidget(stabilization_group)

        # Actions
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_group)

        self.snapshotButton = QPushButton("Save Snapshot")
        self.snapshotButton.setMinimumHeight(40)
        self.snapshotButton.setEnabled(False)
        actions_layout.addWidget(self.snapshotButton)

        self.cleanupButton = QPushButton("Cleanup Files")
        self.cleanupButton.setMinimumHeight(40)
        actions_layout.addWidget(self.cleanupButton)

        controls_layout.addWidget(actions_group)

        # Add stretch to push controls to top
        controls_layout.addStretch()

        main_layout.addWidget(controls_group, stretch=1)

        # Status bar
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready")

    def init_yolo_model(self):
        """Initialize YOLO model"""
        try:
            # Set your model weights path here
            # Windows example:
            MODEL_WEIGHTS = r"best.pt"  # Update this path to your model location
            # Linux example: MODEL_WEIGHTS = "/home/user/models/best.pt"

            self.yolo_model = YOLOInference(MODEL_WEIGHTS)
            print(f"YOLO model loaded successfully from: {MODEL_WEIGHTS}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.yolo_model = None
            QMessageBox.warning(
                self,
                "Model Error",
                f"Failed to load YOLO model:\n{str(e)}\n\nPlease check the model path in main.py",
            )

    def setup_connections(self):
        """Setup signal/slot connections"""
        # Connect UI elements
        self.startButton.clicked.connect(self.start_camera)
        self.stopButton.clicked.connect(self.stop_camera)
        self.snapshotButton.clicked.connect(self.save_snapshot)
        self.cleanupButton.clicked.connect(self.manual_cleanup)
        self.confidenceSlider.valueChanged.connect(self.update_confidence)
        self.beepCheckbox.toggled.connect(self.toggle_beep)

        # Connect stabilization controls
        self.historySizeSlider.valueChanged.connect(self.update_history_size)
        self.stabilizationCheckbox.toggled.connect(self.toggle_stabilization)
        self.clearHistoryButton.clicked.connect(self.clear_prediction_history)

        # Connect toolbar actions
        self.actionStart.triggered.connect(self.start_camera)
        self.actionStop.triggered.connect(self.stop_camera)
        self.actionSnapshot.triggered.connect(self.save_snapshot)
        self.actionExit.triggered.connect(self.close)
        self.actionAbout.triggered.connect(self.show_about)

    def start_camera(self):
        """Start the camera and video processing thread"""
        if self.is_camera_running:
            return

        if self.yolo_model is None:
            self.statusbar.showMessage("Error: YOLO model not loaded")
            return

        try:
            camera_index = self.cameraIndexSpin.value()
            history_size = self.historySizeSlider.value()

            # Show status message
            self.statusbar.showMessage("Searching for laptop camera...")

            # Create video worker and thread
            self.video_worker = VideoWorker(camera_index, self.yolo_model, history_size)
            self.video_thread = QThread()
            self.video_worker.moveToThread(self.video_thread)

            # Connect signals
            self.video_worker.frame_ready.connect(self.update_video_frame)
            self.video_worker.fps_updated.connect(self.update_fps)
            self.video_worker.error_occurred.connect(self.handle_error)
            self.video_thread.started.connect(self.video_worker.run)
            self.video_worker.finished.connect(self.video_thread.quit)
            self.video_worker.finished.connect(self.video_worker.deleteLater)
            self.video_thread.finished.connect(self.video_thread.deleteLater)

            # Start the thread
            self.video_thread.start()

            self.is_camera_running = True
            self.startButton.setEnabled(False)
            self.stopButton.setEnabled(True)
            self.snapshotButton.setEnabled(True)
            self.cameraIndexSpin.setEnabled(False)

            # Update toolbar
            self.actionStart.setEnabled(False)
            self.actionStop.setEnabled(True)
            self.actionSnapshot.setEnabled(True)

            self.statusbar.showMessage("Laptop camera started - detection active")

        except Exception as e:
            self.statusbar.showMessage(f"Error starting laptop camera: {e}")

    def stop_camera(self):
        """Stop the camera and video processing thread"""
        if not self.is_camera_running:
            return

        try:
            if self.video_worker:
                self.video_worker.stop()
                self.video_worker = None

            if self.video_thread:
                self.video_thread.quit()
                self.video_thread.wait()
                self.video_thread = None

            self.is_camera_running = False
            self.startButton.setEnabled(True)
            self.stopButton.setEnabled(False)
            self.snapshotButton.setEnabled(False)
            self.cameraIndexSpin.setEnabled(True)

            # Update toolbar
            self.actionStart.setEnabled(True)
            self.actionStop.setEnabled(False)
            self.actionSnapshot.setEnabled(False)

            self.videoLabel.setText(
                "Click 'Start Camera' to begin laptop camera detection"
            )
            self.statusbar.showMessage("Laptop camera stopped")

        except Exception as e:
            self.statusbar.showMessage(f"Error stopping laptop camera: {e}")

    def update_video_frame(self, pixmap):
        """Update the video display with new frame"""
        self.videoLabel.setPixmap(pixmap)

    def update_fps(self, fps):
        """Update FPS display"""
        self.current_fps = fps

    def update_confidence(self):
        """Update confidence threshold"""
        confidence = self.confidenceSlider.value() / 100.0
        self.confidenceValueLabel.setText(f"{confidence:.2f}")

        if self.video_worker:
            self.video_worker.set_confidence_threshold(confidence)

    def update_history_size(self):
        """Update prediction history size"""
        history_size = self.historySizeSlider.value()
        self.historySizeLabel.setText(str(history_size))

        if self.video_worker:
            self.video_worker.set_prediction_history_size(history_size)

    def toggle_beep(self, enabled):
        """Toggle beep sound on/off"""
        if self.video_worker:
            self.video_worker.set_beep_enabled(enabled)

    def toggle_stabilization(self, enabled):
        """Toggle prediction stabilization on/off"""
        if self.video_worker:
            if enabled:
                # Re-enable stabilization by setting history size
                history_size = self.historySizeSlider.value()
                self.video_worker.set_prediction_history_size(history_size)
            else:
                # Disable stabilization by setting history size to 1
                self.video_worker.set_prediction_history_size(1)

    def clear_prediction_history(self):
        """Clear prediction history"""
        if self.video_worker:
            self.video_worker.clear_prediction_history()
            self.statusbar.showMessage("Prediction history cleared")

    def save_snapshot(self):
        """Save current frame as snapshot with bounding boxes and predictions"""
        if self.video_worker and self.video_worker.current_frame is not None:
            try:
                import datetime
                import os

                # Get the frame with detections from video worker
                frame_with_boxes = self.video_worker.get_current_frame_with_detections()
                if frame_with_boxes is None:
                    # Fallback to original frame if no detections available
                    frame_with_boxes = self.video_worker.current_frame.copy()

                # Create snapshots directory if it doesn't exist
                snapshots_dir = "snapshots"
                if not os.path.exists(snapshots_dir):
                    os.makedirs(snapshots_dir)

                # Save the processed frame with bounding boxes
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(snapshots_dir, f"snapshot_{timestamp}.jpg")
                cv2.imwrite(filename, frame_with_boxes)

                # Clean up old snapshots (keep only last 10)
                self.cleanup_old_snapshots(snapshots_dir, max_files=10)

                # Show success message with file count
                snapshot_count = len(
                    [f for f in os.listdir(snapshots_dir) if f.startswith("snapshot_")]
                )
                self.statusbar.showMessage(
                    f"Snapshot saved with predictions: {filename} (Total: {snapshot_count})"
                )

            except Exception as e:
                self.statusbar.showMessage(f"Error saving snapshot: {e}")
        else:
            self.statusbar.showMessage("No frame available for snapshot")

    def update_status(self):
        """Update status bar with current information"""
        if self.is_camera_running and hasattr(self, "current_fps"):
            fps_text = f"FPS: {self.current_fps:.1f}"
            confidence = self.confidenceSlider.value() / 100.0
            conf_text = f"Confidence: {confidence:.2f}"

            # Add stabilization info
            if self.video_worker:
                history_size = self.video_worker.get_prediction_history_size()
                history_length = self.video_worker.get_prediction_history_length()
                stabilization_text = f"Stabilization: {history_length}/{history_size}"
                self.statusbar.showMessage(
                    f"{fps_text} | {conf_text} | {stabilization_text}"
                )
            else:
                self.statusbar.showMessage(f"{fps_text} | {conf_text}")

    def handle_error(self, error_msg):
        """Handle errors from video worker"""
        self.statusbar.showMessage(f"Error: {error_msg}")
        self.stop_camera()

    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(
            self,
            "About YOLOv5 Mask Detection",
            "YOLOv5 Mask Detection Desktop App\n\n"
            "A PyQt5 application for real-time mask detection using YOLOv5.\n\n"
            "Features:\n"
            "• Real-time webcam detection\n"
            "• Three classes: with_mask, without_mask, mask_weared_incorrect\n"
            "• Adjustable confidence threshold\n"
            "• Audio alerts for without_mask detection\n"
            "• Snapshot capture with predictions\n"
            "• Prediction stabilization with majority voting\n"
            "• Multi-threaded processing\n\n"
            "Built with PyQt5, OpenCV, and YOLOv5",
        )

    def cleanup_old_snapshots(self, directory, max_files=10):
        """Clean up old snapshot files, keeping only the most recent ones"""
        try:
            import os
            import glob

            # Get all jpg files in the directory
            pattern = os.path.join(directory, "snapshot_*.jpg")
            files = glob.glob(pattern)

            # Sort files by modification time (newest first)
            files.sort(key=lambda x: os.path.getmtime(x), reverse=True)

            # Remove files beyond the max_files limit
            for old_file in files[max_files:]:
                try:
                    os.remove(old_file)
                    print(f"Removed old snapshot: {old_file}")
                except Exception as e:
                    print(f"Error removing old snapshot {old_file}: {e}")

        except Exception as e:
            print(f"Error during cleanup: {e}")

    def cleanup_unnecessary_files(self):
        """Clean up unnecessary files created during runtime"""
        try:
            import os
            import glob

            # List of file patterns to clean up
            cleanup_patterns = [
                "*.tmp",  # Temporary files
                "*.log",  # Log files
                "*.cache",  # Cache files
                "__pycache__/*",  # Python cache directories
                "*.pyc",  # Compiled Python files
                "*.pyo",  # Optimized Python files
            ]

            # Clean up files in current directory
            for pattern in cleanup_patterns:
                files = glob.glob(pattern)
                for file_path in files:
                    try:
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                            print(f"Removed unnecessary file: {file_path}")
                        elif os.path.isdir(file_path):
                            import shutil

                            shutil.rmtree(file_path)
                            print(f"Removed unnecessary directory: {file_path}")
                    except Exception as e:
                        print(f"Error removing {file_path}: {e}")

        except Exception as e:
            print(f"Error during file cleanup: {e}")

    def manual_cleanup(self):
        """Manual cleanup triggered by user button"""
        try:
            import os

            # Clean up unnecessary files
            self.cleanup_unnecessary_files()

            # Clean up old snapshots if snapshots directory exists
            snapshots_dir = "snapshots"
            if os.path.exists(snapshots_dir):
                self.cleanup_old_snapshots(snapshots_dir, max_files=10)

            self.statusbar.showMessage("Cleanup completed successfully")

        except Exception as e:
            self.statusbar.showMessage(f"Error during cleanup: {e}")

    def closeEvent(self, event):
        """Handle application close event"""
        self.stop_camera()
        # Clean up unnecessary files before closing
        self.cleanup_unnecessary_files()
        event.accept()


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)

    # Set application style
    app.setStyle("Fusion")

    # Create and show main window
    window = MainWindow()
    window.show()

    # Start event loop
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
