
NOTE: Run "face_motion.py"

# Face Detection + Motion Detection

A real-time computer vision application using **OpenCV** and **YOLO** for face detection and basic face-motion tracking.

The current version is designed for testing with a local webcam on Windows. It can also simulate difficult lighting conditions using blur, Gaussian noise, and a lightweight night-mode enhancement pipeline.

## Features

- Real-time face detection using YOLO
- Face confidence score
- Basic face ID tracking between consecutive frames
- Face movement estimation in pixels
- Moving / stationary classification
- Face count display
- Optional blur simulation
- Optional Gaussian noise simulation
- Lightweight night-mode enhancement
- FPS monitoring
- Windows webcam support
- Keyboard controls

## Current Pipeline

```text
Camera
   ↓
Frame Capture
   ↓
Optional Blur
   ↓
Optional Noise
   ↓
Optional Night Enhancement
   ↓
YOLO Face Detection
   ↓
Basic Face Tracking
   ↓
Motion Estimation
   ↓
Display
```

## Requirements

- Windows 10/11
- Python 3.10+ recommended
- OpenCV
- NumPy
- Ultralytics
- YOLO face model

## Installation

Create and activate a Windows virtual environment:

```powershell
cd C:\Python\face_detection
py -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install ultralytics opencv-python numpy
```

## Model

Place the YOLO face model inside the project.

Example:

```text
face_detection/
├── face_motion.py
├── yolo_face/
│   └── yolo-face/
│       └── yolov11n-face.pt
└── venv/
```

The current program uses:

```python
MODEL_PATH = r"C:\Python\face_detection\yolo_face\yolo-face\yolov11n-face.pt"
```

Change this path if your model is stored elsewhere.

## Running

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Run:

```powershell
python face_motion.py
```

## Controls

The OpenCV camera window must have keyboard focus.

| Key | Action |
|---|---|
| `Q` | Quit |
| `B` | Toggle blur |
| `N` | Toggle Gaussian noise |
| `L` | Toggle night mode, if enabled in the current version |

## Configuration

Important parameters can be adjusted in `face_motion.py`.

### Face detection

```python
CONFIDENCE_THRESHOLD = 0.40
```

Higher values reduce weak detections but may miss difficult faces.

Lower values can detect more faces but may increase false detections.

### Motion detection

```python
MOTION_THRESHOLD = 12
```

This is the minimum movement in pixels used to classify a detected face as moving.

Examples:

```text
Lower threshold
→ More sensitive to small movement

Higher threshold
→ Less sensitive to small movement
```

### Camera

```python
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30
```

The Windows camera is opened using the Windows-compatible OpenCV backend.

## Night Mode

Night mode is intended to improve the visibility of dark frames before YOLO inference.

The lightweight enhancement approach uses:

1. Gamma correction
2. CLAHE local contrast enhancement

Example parameters:

```python
NIGHT_GAMMA = 1.4
CLAHE_CLIP = 1.5
CLAHE_GRID = (8, 8)
```

### Gamma

```text
Lower gamma
→ Less brightening

Higher gamma
→ Stronger brightening
→ Can expose more image noise
```

A useful starting range is approximately:

```text
1.2 – 1.7
```

### CLAHE

`CLAHE_CLIP` controls local contrast enhancement.

A useful starting range is:

```text
1.0 – 2.5
```

Heavy denoising such as `fastNlMeansDenoisingColored()` is intentionally avoided in the real-time pipeline because it can significantly reduce FPS.

## Performance

The current webcam setup can operate around real-time speed depending on:

- CPU/GPU
- YOLO model size
- YOLO input resolution
- Camera resolution
- Night-mode processing
- Other running applications

Night-mode enhancement currently reduces performance compared with normal processing. Around **20 FPS** has been observed during testing.

For faster YOLO inference, a smaller inference size can be used:

```python
results = model.predict(
    source=processed_frame,
    conf=0.40,
    imgsz=320,
    verbose=False
)
```

## Motion Detection

The current implementation uses face-center displacement.

For each detected face:

```text
Current face center
        ↓
Previous face center
        ↓
Euclidean distance
        ↓
Movement threshold
        ↓
MOVING / STATIONARY
```

The current tracker is a simple centroid-based tracker intended for experimentation and learning.

It is not yet a production-grade multi-object tracker.

## Limitations

The current version has several limitations:

- Basic centroid tracking
- Face IDs may change when faces disappear and reappear
- Occlusion handling is limited
- Camera shake can affect motion estimation
- Very dark scenes can still produce poor detections
- Software enhancement cannot recover details that were never captured by the camera
- Current testing is focused on webcam input
- No database or event storage
- No face recognition / identity recognition
- No RTSP/CCTV integration yet

## Future Improvements

Possible future development:

```text
Current
  ↓
Better tracking
  ↓
Adaptive night mode
  ↓
Automatic brightness detection
  ↓
CCTV video-file input
  ↓
RTSP stream support
  ↓
Multi-camera processing
  ↓
Event detection
  ↓
Database
  ↓
Monitoring dashboard
```

Potential tracking technologies:

- ByteTrack
- BoT-SORT
- Other multi-object tracking algorithms

## Project Status

**Current status: Development / Experimental**

Implemented:

- [x] YOLO face detection
- [x] Webcam input
- [x] Face confidence
- [x] Basic face tracking
- [x] Motion estimation
- [x] Blur simulation
- [x] Noise simulation
- [x] Night enhancement
- [x] FPS monitoring
- [x] Windows support

Planned:

- [ ] Better multi-face tracking
- [ ] Adaptive night mode
- [ ] Improved motion analysis
- [ ] CCTV video input
- [ ] RTSP support
- [ ] Event logging
- [ ] Database integration
- [ ] Monitoring dashboard

## Disclaimer

This project is intended for computer-vision experimentation, learning, and development. Performance and detection accuracy depend on camera quality, lighting conditions, model quality, and hardware.
