# YOLOv5 Mask Detection Desktop App

A PyQt5 desktop application for real-time mask detection using YOLOv5 model with prediction stabilization.

## Features

### Core Detection
- **Real-time mask detection** using laptop camera
- **Three detection classes**:
  - `with_mask` (Green bounding box)
  - `without_mask` (Red bounding box) 
  - `mask_weared_incorrect` (Orange bounding box)
- **Adjustable confidence threshold** (10% - 90%)
- **Audio alerts** for "without_mask" detections
- **Multi-threaded processing** for smooth performance

### Prediction Stabilization
- **Majority voting system** over the last N frames (3-15 configurable)
- **Reduces prediction flickering** by using the most frequent prediction
- **Grid-based detection tracking** for consistent identification
- **Real-time stabilization status** display in status bar
- **Configurable history size** via slider control
- **Enable/disable stabilization** with checkbox
- **Clear history button** to reset stabilization

### Snapshot Functionality
- **Save snapshots with bounding boxes and predictions**
- **Automatic organization** in `snapshots/` directory
- **Timestamped filenames** (e.g., `snapshot_20241201_143022.jpg`)
- **Automatic cleanup** - keeps only the 10 most recent snapshots
- **Real-time detection overlay** - snapshots include current detections with confidence scores

### File Management
- **Automatic cleanup** of unnecessary files:
  - Temporary files (`*.tmp`)
  - Log files (`*.log`)
  - Cache files (`*.cache`)
  - Python cache directories (`__pycache__/`)
  - Compiled Python files (`*.pyc`, `*.pyo`)
- **Manual cleanup button** for immediate file cleanup
- **Automatic cleanup** on application exit

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the YOLOv5 model file (`best.pt`) in the project directory

3. Run the application:
```bash
python main.py
```

## Usage

### Starting Detection
1. Click "Start Camera" to begin real-time detection
2. Adjust confidence threshold using the slider
3. Toggle beep alerts using the checkbox

### Prediction Stabilization
1. **History Size**: Adjust the number of frames to consider for stabilization (3-15)
   - Larger values = more stable but slower to adapt to changes
   - Smaller values = faster adaptation but less stable
2. **Enable/Disable**: Toggle stabilization on/off
3. **Clear History**: Reset the prediction history (useful when changing subjects)
4. **Status Display**: Monitor stabilization progress in the status bar

### Saving Snapshots
1. Click "Save Snapshot" to capture current frame with detections
2. Snapshots are automatically saved to `snapshots/` directory
3. Each snapshot includes:
   - Bounding boxes around detected faces
   - Class labels with confidence scores
   - Timestamp in filename

### File Cleanup
1. Click "Cleanup Files" to manually remove unnecessary files
2. Application automatically cleans up on exit
3. Only the 10 most recent snapshots are kept

## File Structure

```
yolo detection/
├── main.py              # Main application entry point
├── video_worker.py      # Video processing and YOLO inference with stabilization
├── yolo_infer.py        # YOLO model wrapper
├── main_window.ui       # PyQt5 UI definition
├── best.pt              # YOLOv5 model weights
├── requirements.txt     # Python dependencies
├── snapshots/           # Saved snapshots directory (auto-created)
└── README.md           # This file
```

## Technical Details

### Architecture
- **MainWindow**: PyQt5 GUI and application logic
- **VideoWorker**: QThread for camera capture and YOLO processing with stabilization
- **YOLOInference**: Model loading and prediction wrapper

### Detection Pipeline
1. Camera frame capture
2. YOLO inference with current confidence threshold
3. **Prediction stabilization** using majority voting over history
4. Bounding box drawing with stable class labels
5. Audio alert for "without_mask" detections
6. Frame display in GUI

### Prediction Stabilization Algorithm
1. **Detection Tracking**: Uses grid-based IDs to track detections across frames
2. **History Management**: Maintains a deque of recent predictions (configurable size)
3. **Majority Voting**: For each tracked detection, finds the most frequent class
4. **Confidence Averaging**: Calculates average confidence across history
5. **Stable Output**: Uses most frequent class with averaged confidence

### Snapshot Process
1. Get current frame with detections from VideoWorker
2. Create snapshots directory if needed
3. Save frame with bounding boxes and predictions
4. Clean up old snapshots (keep last 10)
5. Update status with file count

## Troubleshooting

### Camera Issues
- Ensure camera permissions are granted
- Check if other applications are using the camera
- Try different camera indices (0-10)

### Model Loading Issues
- Verify `best.pt` file exists in project directory
- Check PyTorch installation
- Ensure model file is compatible with YOLOv5

### Performance Issues
- Lower confidence threshold for faster processing
- Reduce prediction history size for less memory usage
- Close other applications using camera
- Check system resources

### Stabilization Issues
- **Too much flickering**: Increase history size
- **Too slow to adapt**: Decrease history size
- **Incorrect tracking**: Clear history when changing subjects
- **Memory usage**: Reduce history size if experiencing lag

## Dependencies

- PyQt5
- OpenCV (cv2)
- PyTorch
- NumPy
- winsound (Windows)

## License

This project is for educational and research purposes.
