#!/usr/bin/env python3
"""
Video Worker Thread for YOLOv5 Mask Detection
Handles camera capture, YOLO inference, and frame processing
"""

import cv2
import numpy as np
import time
from collections import deque
from PyQt5.QtCore import QObject, pyqtSignal, QMutex, Qt
from PyQt5.QtGui import QImage, QPixmap
import winsound
import threading


class VideoWorker(QObject):
    """Worker thread for video processing and YOLO inference"""

    # Signals
    frame_ready = pyqtSignal(QPixmap)
    fps_updated = pyqtSignal(float)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, camera_index, yolo_model, prediction_history_size=5):
        super().__init__()
        self.camera_index = camera_index
        self.yolo_model = yolo_model
        self.running = False
        self.cap = None
        self.confidence_threshold = 0.5
        self.beep_enabled = True
        self.current_frame = None
        self.current_frame_with_detections = None  # Store frame with drawn detections
        self.last_beep_time = 0
        self.beep_cooldown = 2.0  # Seconds between beeps
        self.mutex = QMutex()

        # Prediction stabilization
        self.prediction_history_size = prediction_history_size
        self.prediction_history = deque(maxlen=prediction_history_size)
        self.stable_predictions = {}  # Store stable predictions per detection ID

        # FPS calculation
        self.frame_count = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0

    def set_confidence_threshold(self, threshold):
        """Set confidence threshold for detection"""
        self.mutex.lock()
        self.confidence_threshold = threshold
        self.mutex.unlock()

    def set_beep_enabled(self, enabled):
        """Enable or disable beep sound"""
        self.mutex.lock()
        self.beep_enabled = enabled
        self.mutex.unlock()

    def set_prediction_history_size(self, size):
        """Set the size of prediction history for stabilization"""
        self.mutex.lock()
        self.prediction_history_size = size
        # Resize the deque if needed
        if len(self.prediction_history) > size:
            # Remove oldest predictions to match new size
            while len(self.prediction_history) > size:
                self.prediction_history.popleft()
        self.mutex.unlock()

    def find_laptop_camera(self):
        """Find and return the laptop camera index"""
        print("Searching for laptop camera...")

        # Try common laptop camera indices
        camera_indices = [0, 1, 2, 3]

        for idx in camera_indices:
            print(f"Testing camera index {idx}...")
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # Use DirectShow for Windows

            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Found laptop camera at index {idx}")
                    cap.release()
                    return idx
                cap.release()

        print("No laptop camera found, using default index 0")
        return 0

    def run(self):
        """Main processing loop"""
        try:
            # Find laptop camera
            laptop_camera_index = self.find_laptop_camera()

            # Initialize camera with laptop camera index
            print(f"Opening laptop camera at index {laptop_camera_index}")
            self.cap = cv2.VideoCapture(laptop_camera_index, cv2.CAP_DSHOW)

            if not self.cap.isOpened():
                print(
                    "Failed to open laptop camera with DirectShow, trying default backend..."
                )
                self.cap = cv2.VideoCapture(laptop_camera_index)

            if not self.cap.isOpened():
                self.error_occurred.emit(
                    "Failed to open laptop camera. Please check camera permissions and ensure no other application is using the camera."
                )
                return

            # Set camera properties for laptop camera
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # Enable autofocus

            print(f"Laptop camera opened successfully at index {laptop_camera_index}")

            self.running = True
            self.frame_count = 0
            self.fps_start_time = time.time()

            while self.running:
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    self.error_occurred.emit("Failed to read frame from laptop camera")
                    break

                # Store current frame
                self.current_frame = frame.copy()

                # Process frame with YOLO
                processed_frame = self.process_frame(frame)

                # Store the processed frame with detections
                self.current_frame_with_detections = processed_frame.copy()

                # Convert to QPixmap and emit
                pixmap = self.cv2_to_qpixmap(processed_frame)
                self.frame_ready.emit(pixmap)

                # Update FPS
                self.update_fps()

                # Small delay to prevent excessive CPU usage
                time.sleep(0.01)

        except Exception as e:
            self.error_occurred.emit(f"Video processing error: {str(e)}")
        finally:
            self.cleanup()
            self.finished.emit()

    def process_frame(self, frame):
        """Process frame with YOLO detection and draw overlays"""
        try:
            # Get current confidence threshold
            self.mutex.lock()
            conf_threshold = self.confidence_threshold
            beep_enabled = self.beep_enabled
            self.mutex.unlock()

            # Run YOLO inference
            detections = self.yolo_model.predict(frame, conf_threshold)

            # Update prediction history and get stable predictions
            stable_detections = self.update_prediction_history(detections)

            # Draw detections with stable predictions
            processed_frame = self.draw_detections(
                frame, stable_detections, beep_enabled
            )

            # Store frame with detections for snapshot saving
            self.current_frame_with_detections = processed_frame.copy()

            return processed_frame

        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame

    def update_prediction_history(self, detections):
        """Update prediction history and return stable predictions"""
        self.mutex.lock()

        # Add current detections to history
        current_predictions = []
        for detection in detections:
            x1, y1, x2, y2, confidence, class_id = detection
            # Create a detection ID based on position (simplified tracking)
            detection_id = f"{int(x1//50)}_{int(y1//50)}"  # Grid-based ID
            current_predictions.append(
                {
                    "id": detection_id,
                    "detection": detection,
                    "class_id": int(class_id),
                    "confidence": confidence,
                }
            )

        # Add to history
        self.prediction_history.append(current_predictions)

        # Calculate stable predictions using majority voting
        stable_detections = []

        if (
            len(self.prediction_history) >= 2
        ):  # Need at least 2 frames for stabilization
            # Get all detection IDs from recent history
            all_ids = set()
            for predictions in self.prediction_history:
                for pred in predictions:
                    all_ids.add(pred["id"])

            # For each detection ID, find the most frequent class
            for detection_id in all_ids:
                class_votes = {}
                total_confidence = 0
                count = 0

                # Count votes for each class
                for predictions in self.prediction_history:
                    for pred in predictions:
                        if pred["id"] == detection_id:
                            class_id = pred["class_id"]
                            class_votes[class_id] = class_votes.get(class_id, 0) + 1
                            total_confidence += pred["confidence"]
                            count += 1

                if count > 0:
                    # Find the most frequent class
                    most_frequent_class = max(class_votes, key=class_votes.get)
                    avg_confidence = total_confidence / count

                    # Get the most recent detection for this ID
                    most_recent_detection = None
                    for predictions in reversed(self.prediction_history):
                        for pred in predictions:
                            if pred["id"] == detection_id:
                                most_recent_detection = pred["detection"]
                                break
                        if most_recent_detection is not None:
                            break

                    if most_recent_detection is not None:
                        x1, y1, x2, y2, _, _ = most_recent_detection
                        # Create stable detection with most frequent class
                        stable_detection = [
                            x1,
                            y1,
                            x2,
                            y2,
                            avg_confidence,
                            most_frequent_class,
                        ]
                        stable_detections.append(stable_detection)
        else:
            # Not enough history yet, use current detections
            stable_detections = detections

        self.mutex.unlock()
        return stable_detections

    def draw_detections(self, frame, detections, beep_enabled):
        """Draw bounding boxes and labels on frame"""
        frame_copy = frame.copy()
        without_mask_detected = False

        # Class names and colors
        class_names = ["with_mask", "without_mask", "mask_weared_incorrect"]
        colors = {
            "with_mask": (0, 255, 0),  # Green
            "without_mask": (0, 0, 255),  # Red
            "mask_weared_incorrect": (0, 165, 255),  # Orange
        }

        for detection in detections:
            x1, y1, x2, y2, confidence, class_id = detection

            # Ensure class_id is within range
            if class_id >= len(class_names):
                continue

            class_name = class_names[int(class_id)]
            color = colors.get(class_name, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame_copy, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # Prepare label text with stabilization indicator
            label = f"{class_name} {confidence:.2f} (Stable)"

            # Draw filled rectangle for text background
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame_copy,
                (int(x1), int(y1) - text_height - 10),
                (int(x1) + text_width, int(y1)),
                color,
                -1,
            )

            # Draw text
            cv2.putText(
                frame_copy,
                label,
                (int(x1), int(y1) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # Check for without_mask detection for beep
            if class_name == "without_mask":
                without_mask_detected = True

        # Play beep if without_mask detected and beep is enabled
        if without_mask_detected and beep_enabled:
            self.play_beep()

        return frame_copy

    def play_beep(self):
        """Play a short beep sound with cooldown"""
        current_time = time.time()
        if current_time - self.last_beep_time > self.beep_cooldown:
            try:
                # Play beep sound (Windows)
                winsound.Beep(800, 200)  # 800Hz for 200ms
                self.last_beep_time = current_time
            except:
                # Fallback for non-Windows systems
                print("\a")  # ASCII bell character
                self.last_beep_time = current_time

    def cv2_to_qpixmap(self, cv_img):
        """Convert OpenCV image to QPixmap"""
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

            # Get image dimensions
            height, width, channel = rgb_image.shape
            bytes_per_line = 3 * width

            # Create QImage
            q_image = QImage(
                rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888
            )

            # Scale image to fit display while maintaining aspect ratio
            pixmap = QPixmap.fromImage(q_image)
            scaled_pixmap = pixmap.scaled(
                800, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )

            return scaled_pixmap

        except Exception as e:
            print(f"Error converting image: {e}")
            # Return empty pixmap on error
            return QPixmap(800, 600)

    def update_fps(self):
        """Calculate and emit current FPS"""
        self.frame_count += 1
        current_time = time.time()

        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.frame_count / (current_time - self.fps_start_time)
            self.fps_updated.emit(self.current_fps)

            # Reset counters
            self.frame_count = 0
            self.fps_start_time = current_time

    def stop(self):
        """Stop the processing loop"""
        self.running = False

    def get_current_frame_with_detections(self):
        """Get the current frame with drawn detections"""
        return (
            self.current_frame_with_detections.copy()
            if self.current_frame_with_detections is not None
            else None
        )

    def get_prediction_history_size(self):
        """Get current prediction history size"""
        return self.prediction_history_size

    def get_prediction_history_length(self):
        """Get current number of predictions in history"""
        return len(self.prediction_history)

    def clear_prediction_history(self):
        """Clear prediction history"""
        self.mutex.lock()
        self.prediction_history.clear()
        self.stable_predictions.clear()
        self.mutex.unlock()

    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
            self.cap = None
