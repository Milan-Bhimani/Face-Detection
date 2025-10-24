# AI Face Detection System

A comprehensive computer vision system that combines object detection, face detection, and facial expression recognition using PyTorch, YOLO, and OpenCV.

## Features

### 🎯 **Multi-Mode Detection**
- **Object Detection** - Detect and classify everyday objects using YOLOv8
- **Face Detection** - Identify faces in real-time using OpenCV Haar cascades
- **Facial Expression Recognition** - Analyze emotions and expressions

### 🎭 **Supported Facial Expressions**
- **Happy** - "Joyful / Pleased"
- **Sad** - "Unhappy / Down" 
- **Angry** - "Mad / Frustrated"
- **Surprised** - "Shocked / Amazed"
- **Neutral** - "Calm / Relaxed"
- **Smiling** - "Content / Friendly"
- **Winking** - "Playful / Flirty"

### 🖥️ **Display Options**
- Real-time camera feed
- Video file processing
- Image analysis
- Full-screen mode support
- Recording capabilities

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (optional, for acceleration)
- Webcam (for live detection)

### Required Packages
```bash
# Install PyTorch with CUDA support (recommended)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install ultralytics opencv-python numpy
```

### Quick Setup
1. Clone or download this repository
2. Install the required packages above
3. Run the system:
```bash
python detect_face.py --camera --mode all
```

## Usage

### Basic Commands

#### **Camera Detection**
```bash
# All detection modes (objects + faces + expressions)
python detect_face.py --camera --mode all

# Object detection only
python detect_face.py --camera --mode objects

# Face detection only
python detect_face.py --camera --mode faces

# Facial expression detection only
python detect_face.py --camera --mode expressions
```

#### **Video File Processing**
```bash
# Process video file
python detect_face.py --video path/to/your/video.mp4 --mode all

# Process with recording
python detect_face.py --video input.mp4 --record output.mp4 --mode expressions
```

#### **Image Analysis**
```bash
# Analyze single image
python detect_face.py --image path/to/image.jpg --mode all

# Save annotated result
python detect_face.py --image input.jpg --save --mode expressions
```

### Advanced Options

#### **Full Screen Mode**
```bash
# Start in fullscreen
python detect_face.py --camera --mode expressions --fullscreen

# Toggle fullscreen during runtime with 'f' key
```

#### **Performance Tuning**
```bash
# Adjust detection intervals (lower = more frequent detection)
python detect_face.py --camera --face-interval 3 --expression-interval 2

# Set custom resolution
python detect_face.py --camera --width 1280 --height 720

# Use specific GPU device
python detect_face.py --camera --device 0

# CPU-only mode
python detect_face.py --camera --device cpu
```

#### **Recording and Saving**
```bash
# Record camera feed with annotations
python detect_face.py --camera --record output.mp4 --mode all

# Save annotated images
python detect_face.py --image input.jpg --save --mode expressions
```

## Controls

### **Keyboard Shortcuts (During Runtime)**
- **'q'** - Quit the application
- **'f'** - Toggle fullscreen mode
- **'Esc'** - Exit fullscreen mode

### **Visual Indicators**
- **Green boxes** - Detected objects with confidence scores
- **Orange boxes** - Detected faces
- **Blue boxes** - Faces with expression analysis
- **Purple text** - Expression meanings and descriptions

## Command Line Arguments

| Argument | Description | Default | Example |
|----------|-------------|---------|---------|
| `--camera` | Use webcam input | - | `--camera` |
| `--video` | Process video file | - | `--video video.mp4` |
| `--image` | Analyze image file | - | `--image photo.jpg` |
| `--mode` | Detection mode | `all` | `--mode expressions` |
| `--model` | YOLO model weights | `yolov8n.pt` | `--model yolov8s.pt` |
| `--device` | Processing device | `auto` | `--device cpu` |
| `--conf` | Detection confidence | `0.25` | `--conf 0.5` |
| `--width` | Force video width | - | `--width 1280` |
| `--height` | Force video height | - | `--height 720` |
| `--record` | Save output video | - | `--record out.mp4` |
| `--save` | Save annotated image | `False` | `--save` |
| `--fullscreen` | Start in fullscreen | `False` | `--fullscreen` |
| `--face-interval` | Face detection frequency | `5` | `--face-interval 3` |
| `--expression-interval` | Expression detection frequency | `3` | `--expression-interval 1` |

## Detection Modes

### **`all` (Default)**
- Detects objects, faces, and expressions simultaneously
- Shows comprehensive analysis with all visual indicators

### **`objects`**
- YOLO-based object detection only
- Identifies common objects like person, car, phone, etc.
- Shows green bounding boxes with object names and confidence

### **`faces`**
- Face detection using OpenCV Haar cascades
- Shows orange bounding boxes around detected faces
- Simple face counting and identification

### **`expressions`**
- Advanced facial expression analysis
- Requires face detection as prerequisite
- Shows blue boxes with expression names and emotional meanings

## Technical Details

### **Architecture**
- **Object Detection**: YOLOv8 (Ultralytics) with PyTorch backend
- **Face Detection**: OpenCV Haar Cascade Classifiers
- **Expression Analysis**: Custom geometric feature analysis
- **GPU Acceleration**: CUDA support for PyTorch operations

### **Performance**
- **Real-time processing** at 30+ FPS (with GPU)
- **Configurable detection intervals** for performance tuning
- **Multi-threaded processing** for smooth video playback

### **Supported Formats**
- **Video**: MP4, AVI, MOV, MKV (OpenCV supported formats)
- **Images**: JPG, PNG, BMP, TIFF (OpenCV supported formats)
- **Cameras**: USB webcams, built-in cameras

## Troubleshooting

### **Common Issues**

#### **"No module named 'torch'"**
```bash
# Install PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### **"Could not open video source"**
- Check camera permissions
- Try different camera index: `--source 1` or `--source 2`
- Use DirectShow on Windows: `--dshow`

#### **Poor Performance**
- Reduce detection frequency: `--face-interval 10 --expression-interval 5`
- Lower resolution: `--width 640 --height 480`
- Use CPU if GPU memory is limited: `--device cpu`

#### **No Faces Detected**
- Ensure good lighting conditions
- Face the camera directly
- Adjust confidence threshold: `--conf 0.1`

### **GPU Issues**
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode if GPU issues
python detect_face.py --camera --device cpu
```

## Examples

### **Basic Usage**
```bash
# Quick start - camera with all features
python detect_face.py --camera

# Expression detection only
python detect_face.py --camera --mode expressions

# Fullscreen expression detection
python detect_face.py --camera --mode expressions --fullscreen
```

### **Video Processing**
```bash
# Analyze video and save result
python detect_face.py --video input.mp4 --record analyzed.mp4 --mode all

# Expression analysis of video
python detect_face.py --video meeting.mp4 --mode expressions
```

### **Batch Image Processing**
```bash
# Analyze and save multiple images
python detect_face.py --image photo1.jpg --save --mode expressions
python detect_face.py --image photo2.jpg --save --mode expressions
```

## System Requirements

### **Minimum**
- Python 3.8+
- 4GB RAM
- Intel/AMD CPU
- Basic webcam

### **Recommended**
- Python 3.9+
- 8GB+ RAM
- NVIDIA GPU with CUDA support
- HD webcam (720p+)

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve the system.

## Acknowledgments

- **Ultralytics** for YOLOv8 implementation
- **OpenCV** for computer vision tools
- **PyTorch** for deep learning framework