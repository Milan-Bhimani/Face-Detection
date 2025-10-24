import argparse
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

# YOLOv8 (Ultralytics)
from ultralytics import YOLO

# Try PyTorch for device check (optional but helpful)
try:
    import torch
except Exception:
    torch = None

# ------------------------------
# Helpers: drawing and utilities
# ------------------------------
GREEN = (0, 220, 0)
ORANGE = (0, 180, 255)
WHITE = (240, 240, 240)
BLACK = (0, 0, 0)
BLUE = (255, 0, 0)
PURPLE = (255, 0, 255)

def draw_box(img, x1, y1, x2, y2, label=None, color=GREEN, thickness=2):
    h, w = img.shape[:2]
    x1 = int(max(0, min(w - 1, x1)))
    y1 = int(max(0, min(h - 1, y1)))
    x2 = int(max(0, min(w - 1, x2)))
    y2 = int(max(0, min(h - 1, y2)))

    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), bs = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
        cv2.putText(img, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2, cv2.LINE_AA)

def put_multiline_text(img, lines, org=(10, 20), color=GREEN, scale=0.6, thickness=2, line_gap=22, max_lines=20):
    x, y = org
    for i, line in enumerate(lines[:max_lines]):
        cv2.putText(img, str(line), (x, y + i * line_gap), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

# ------------------------------
# Simple face detector using OpenCV
# ------------------------------
class SimpleFaceDetector:
    """Simple face detector using OpenCV's Haar cascades"""
    
    def __init__(self):
        # Load the face cascade
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if self.face_cascade.empty():
            print("Warning: Could not load face cascade classifier")
    
    def detect_faces(self, frame_bgr):
        """
        Returns a list of face bounding boxes: [(x1, y1, x2, y2), ...]
        """
        if self.face_cascade.empty():
            return []
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Convert to (x1, y1, x2, y2) format
        face_boxes = []
        for (x, y, w, h) in faces:
            face_boxes.append((x, y, x + w, y + h))
        
        return face_boxes

# ------------------------------
# Facial expression detection using OpenCV
# ------------------------------
class FacialExpressionDetector:
    """Facial expression detector using OpenCV and geometric analysis"""
    
    def __init__(self):
        # Load additional cascade classifiers for facial features
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        self.expression_history = []
        
    def analyze_facial_features(self, face_region, face_bbox):
        """Analyze facial features to determine expression"""
        if face_region.size == 0:
            return "neutral"
        
        gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        h, w = gray_face.shape
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(gray_face, 1.1, 5, minSize=(10, 10))
        
        # Detect smile
        smiles = self.smile_cascade.detectMultiScale(gray_face, 1.8, 20, minSize=(25, 25))
        
        # Analyze brightness and contrast for mood indicators
        mean_brightness = np.mean(gray_face)
        brightness_std = np.std(gray_face)
        
        # Analyze facial geometry
        expression = self.classify_expression(eyes, smiles, mean_brightness, brightness_std, w, h)
        
        return expression
    
    def classify_expression(self, eyes, smiles, brightness, contrast, face_width, face_height):
        """Classify facial expression based on detected features"""
        # Count detected features
        num_eyes = len(eyes)
        num_smiles = len(smiles)
        
        # Basic expression classification
        if num_smiles > 0:
            # Smile detected
            if brightness > 120:  # Brighter face often indicates happiness
                return "happy"
            else:
                return "smiling"
        elif num_eyes >= 2:
            # Both eyes detected, analyze other features
            if brightness < 80:  # Darker face might indicate sadness
                return "sad"
            elif contrast > 50:  # High contrast might indicate surprise or anger
                if brightness > 100:
                    return "surprised"
                else:
                    return "angry"
            else:
                return "neutral"
        elif num_eyes == 1:
            # Only one eye detected, might be winking or profile
            return "winking"
        else:
            # No clear features detected
            if brightness < 70:
                return "sad"
            else:
                return "neutral"
    
    def get_expression_meaning(self, expression):
        """Get the meaning/description of a facial expression"""
        expression_meanings = {
            'happy': 'Joyful / Pleased',
            'sad': 'Unhappy / Down',
            'angry': 'Mad / Frustrated',
            'surprised': 'Shocked / Amazed',
            'neutral': 'Calm / Relaxed',
            'smiling': 'Content / Friendly',
            'winking': 'Playful / Flirty',
            'unknown': 'Unclear expression'
        }
        
        return expression_meanings.get(expression, 'Unknown expression')
    
    def detect_expressions(self, frame, face_boxes):
        """
        Detect facial expressions for given face regions
        Returns: list of dicts with 'bbox', 'expression', 'meaning'
        """
        expressions = []
        
        for face_bbox in face_boxes:
            x1, y1, x2, y2 = face_bbox
            
            # Extract face region
            face_region = frame[y1:y2, x1:x2]
            
            if face_region.size > 0:
                # Analyze facial expression
                expression = self.analyze_facial_features(face_region, face_bbox)
                meaning = self.get_expression_meaning(expression)
                
                expressions.append({
                    'bbox': face_bbox,
                    'expression': expression,
                    'meaning': meaning
                })
        
        return expressions
    

        
        # Check for smile
        if len(smiles) > 0:
            # Strong smile detected
            smile_area = sum([w * h for (x, y, w, h) in smiles])
            face_area = face_width * face_height
            smile_ratio = smile_area / face_area
            
            if smile_ratio > 0.15:
                return "very_happy"
            elif smile_ratio > 0.08:
                return "happy"
            else:
                return "slight_smile"
        
        # Analyze eye characteristics
        if len(eyes) >= 2:
            # Calculate average eye size
            avg_eye_area = sum([w * h for (x, y, w, h) in eyes]) / len(eyes)
            face_area = face_width * face_height
            eye_ratio = avg_eye_area / face_area
            
            # Very small eyes might indicate squinting (happy) or tiredness
            if eye_ratio < 0.008:
                if contrast > 25:  # High contrast suggests active expression
                    return "laughing"
                else:
                    return "tired"
            
            # Large eyes might indicate surprise or alertness
            elif eye_ratio > 0.025:
                return "surprised"
        
        # Analyze overall brightness for mood
        if brightness < 80:  # Darker regions might indicate shadows from frowning
            return "sad"
        elif brightness > 140:  # Very bright might indicate wide eyes/surprise
            return "surprised"
        
        # Analyze contrast for expression intensity
        if contrast > 35:  # High contrast suggests strong expression
            return "focused"
        elif contrast < 15:  # Low contrast might indicate calm/relaxed
            return "calm"
        
        # Default classification
        return "neutral"
    
    def detect_expressions(self, frame, face_boxes):
        """
        Detect facial expressions for given face regions
        Returns: list of dicts with 'bbox', 'expression', 'mood'
        """
        expressions = []
        
        for face_bbox in face_boxes:
            x1, y1, x2, y2 = face_bbox
            
            # Extract face region with some padding
            padding = 10
            face_x1 = max(0, x1 - padding)
            face_y1 = max(0, y1 - padding)
            face_x2 = min(frame.shape[1], x2 + padding)
            face_y2 = min(frame.shape[0], y2 + padding)
            
            face_region = frame[face_y1:face_y2, face_x1:face_x2]
            
            # Analyze the facial expression
            expression = self.analyze_facial_features(face_region, face_bbox)
            mood = self.get_mood_description(expression)
            
            expressions.append({
                'bbox': face_bbox,
                'expression': expression,
                'mood': mood
            })
        
        return expressions
    
    def get_mood_description(self, expression):
        """Get mood description from expression"""
        mood_descriptions = {
            'very_happy': 'Very Happy 😄',
            'happy': 'Happy 😊',
            'slight_smile': 'Content 🙂',
            'laughing': 'Laughing 😆',
            'surprised': 'Surprised 😮',
            'sad': 'Sad 😢',
            'tired': 'Tired 😴',
            'focused': 'Focused 🤔',
            'calm': 'Calm 😌',
            'neutral': 'Neutral 😐'
        }
        
        return mood_descriptions.get(expression, 'Unknown Mood')

# ------------------------------
# YOLO object detection wrapper
# ------------------------------
class YoloDetector:
    def __init__(self, weights="yolov8n.pt", device="auto", half=True, imgsz=640, conf=0.25):
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = float(conf)

        # Decide device
        if device == "auto":
            if torch is not None and torch.cuda.is_available():
                self.device = 0  # GPU 0
            else:
                self.device = "cpu"
        else:
            self.device = device

        # half precision only on CUDA
        self.half = bool(half and self.device != "cpu")

        # Optional: small perf boost on CUDA
        if torch is not None and self.device != "cpu":
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass

    def detect(self, frame_bgr):
        """
        Returns (boxes, names)
        boxes: list of dicts with keys: bbox(x1,y1,x2,y2), cls_id, cls_name, conf
        names: index->class name mapping
        """
        results = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        res = results[0]
        names = res.names
        boxes = []
        if res.boxes is not None:
            for b in res.boxes:
                xyxy = b.xyxy[0].tolist()
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                boxes.append({
                    "bbox": (x1, y1, x2, y2),
                    "cls_id": cls_id,
                    "cls_name": names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id),
                    "conf": conf,
                })
        return boxes, names

# ------------------------------
# Annotation and analysis
# ------------------------------
def annotate_frame(frame_bgr, obj_boxes, face_boxes, expressions=None, show_summary=True, detection_mode="all"):
    annotated = frame_bgr.copy()

    # Draw based on detection mode
    if detection_mode in ["all", "objects"]:
        # Draw object boxes
        for o in obj_boxes:
            x1, y1, x2, y2 = o["bbox"]
            label = f"{o['cls_name']} {o['conf']:.2f}"
            draw_box(annotated, x1, y1, x2, y2, label=label, color=GREEN, thickness=2)

    if detection_mode in ["all", "faces"]:
        # Draw simple face boxes
        for i, (x1, y1, x2, y2) in enumerate(face_boxes):
            label = f"Face {i+1}"
            draw_box(annotated, x1, y1, x2, y2, label=label, color=ORANGE, thickness=2)

    if detection_mode in ["all", "expressions"]:
        # Draw expression boxes and meanings
        if expressions and len(expressions) > 0:
            for i, expr in enumerate(expressions):
                try:
                    x1, y1, x2, y2 = expr["bbox"]
                    expression_label = f"Face {i+1}: {expr.get('expression', 'unknown')}"
                    meaning_label = f"{expr.get('meaning', 'Unknown')}"
                    
                    # Draw face box with expression
                    draw_box(annotated, x1, y1, x2, y2, label=expression_label, color=BLUE, thickness=2)
                    
                    # Draw meaning below the box
                    cv2.putText(annotated, meaning_label, (x1, y2 + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, PURPLE, 2, cv2.LINE_AA)
                except Exception as e:
                    print(f"Error drawing expression {i}: {e}")
                    continue
        else:
            # Draw simple face boxes if no expressions detected
            for i, (x1, y1, x2, y2) in enumerate(face_boxes):
                label = f"Face {i+1}: neutral"
                draw_box(annotated, x1, y1, x2, y2, label=label, color=BLUE, thickness=2)

    # Summary list (top-left) - only show relevant info based on mode
    if show_summary:
        lines = []
        
        if detection_mode in ["all", "objects"]:
            counts = Counter([o["cls_name"] for o in obj_boxes])
            lines.extend([f"{k}: {v}" for k, v in counts.most_common()])
        
        if detection_mode in ["all", "faces"] and face_boxes:
            lines.append(f"Faces: {len(face_boxes)}")
        
        if detection_mode in ["all", "expressions"] and expressions:
            lines.append(f"Expressions: {len(expressions)}")
            for expr in expressions:
                expression = expr.get('expression', 'unknown')
                meaning = expr.get('meaning', 'Unknown')
                lines.append(f"  {expression}: {meaning}")
        
        # Add mode indicator
        mode_text = f"Mode: {detection_mode.upper()}"
        lines.insert(0, mode_text)
        
        put_multiline_text(annotated, lines, org=(10, 22), color=GREEN)
    
    return annotated, Counter()

# ------------------------------
# Image processing
# ------------------------------
def analyze_image(path, detector, face_detector, expression_detector, detection_mode="all", show=True, save=False, save_path=None):
    frame = cv2.imread(path)
    if frame is None:
        raise ValueError(f"Could not read image: {path}")

    # Run detections based on mode
    obj_boxes = []
    face_boxes = []
    expressions = []
    
    if detection_mode in ["all", "objects"]:
        obj_boxes, _ = detector.detect(frame)
    
    if detection_mode in ["all", "faces", "expressions"]:
        face_boxes = face_detector.detect_faces(frame)
    
    if detection_mode in ["all", "expressions"]:
        expressions = expression_detector.detect_expressions(frame, face_boxes)

    annotated, _ = annotate_frame(frame, obj_boxes, face_boxes, expressions, show_summary=True, detection_mode=detection_mode)

    # Console summary based on mode
    print(f"\n=== Detection Mode: {detection_mode.upper()} ===")
    
    if detection_mode in ["all", "objects"]:
        print("Objects found:")
        if obj_boxes:
            counts = Counter([o["cls_name"] for o in obj_boxes])
            for name, c in counts.most_common():
                print(f"- {name}: {c}")
        else:
            print("- none")

    if detection_mode in ["all", "faces"]:
        if face_boxes:
            print(f"\nFaces detected: {len(face_boxes)}")
        else:
            print("\nNo faces detected.")

    if detection_mode in ["all", "expressions"]:
        if expressions:
            print(f"\nExpressions detected: {len(expressions)}")
            for i, expr in enumerate(expressions, 1):
                print(f"- Face {i}: {expr['expression']} ({expr['meaning']})")
        else:
            print("\nNo expressions detected.")

    if show:
        cv2.imshow("Result - press any key to close", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if save:
        if save_path is None:
            base, ext = os.path.splitext(path)
            save_path = f"{base}_annotated{ext or '.jpg'}"
        cv2.imwrite(save_path, annotated)
        print(f"Saved annotated image to: {save_path}")

# ------------------------------
# Video / webcam processing
# ------------------------------
def open_capture(camera=False, source=0, use_dshow=False):
    if camera:
        if use_dshow:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap

def analyze_stream(detector, face_detector, expression_detector, detection_mode="all", source=0, camera=True, show=True, width=None, height=None,
                   face_interval=5, expression_interval=3, record_path=None, use_dshow=False, fullscreen=False):
    cap = open_capture(camera=camera, source=source, use_dshow=use_dshow)

    # Set resolution if requested
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    writer = None
    if record_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or np.isnan(fps) or fps <= 1:
            fps = 30.0
        ret, test_frame = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError("Could not read first frame to start recording.")
        h, w = test_frame.shape[:2]
        writer = cv2.VideoWriter(record_path, fourcc, fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind if it's a file

    last_face_boxes = []
    last_expressions = []
    frame_idx = 0
    is_fullscreen = fullscreen

    print(f"\n=== Starting {detection_mode.upper()} detection mode ===")
    print("Press 'q' to quit, 'f' to toggle fullscreen, 'Esc' to exit fullscreen")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Run detections based on mode
            obj_boxes = []
            current_face_boxes = []
            current_expressions = []
            
            if detection_mode in ["all", "objects"]:
                obj_boxes, _ = detector.detect(frame)
            
            if detection_mode in ["all", "faces", "expressions"]:
                # Face detection every N frames (cache between)
                if face_interval <= 1 or (frame_idx % face_interval == 0):
                    last_face_boxes = face_detector.detect_faces(frame)
                current_face_boxes = last_face_boxes
            
            if detection_mode in ["all", "expressions"]:
                # Expression detection every N frames (cache between)
                if expression_interval <= 1 or (frame_idx % expression_interval == 0):
                    last_expressions = expression_detector.detect_expressions(frame, current_face_boxes)
                current_expressions = last_expressions

            annotated, _ = annotate_frame(frame, obj_boxes, current_face_boxes, current_expressions, show_summary=True, detection_mode=detection_mode)

            if show:
                window_name = "Face Detection - q:quit, f:fullscreen, esc:exit fullscreen"
                
                # Create window if it doesn't exist
                if frame_idx == 0:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    if is_fullscreen:
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('f'):
                    # Toggle fullscreen
                    is_fullscreen = not is_fullscreen
                    if is_fullscreen:
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    else:
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                elif key == 27:  # Escape key
                    # Exit fullscreen
                    is_fullscreen = False
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

            if writer is not None:
                writer.write(annotated)

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

# ------------------------------
# Main / CLI
# ------------------------------
def main():
    parser = argparse.ArgumentParser(description="Object detection + face detection (image or live video)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="Path to an image file")
    src.add_argument("--camera", action="store_true", help="Use webcam (default index 0)")
    src.add_argument("--video", type=str, help="Path to a video file")

    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLOv8 weights")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | cpu | 0")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16")

    parser.add_argument("--face-interval", type=int, default=5, help="Detect faces every N frames")
    parser.add_argument("--expression-interval", type=int, default=3, help="Detect expressions every N frames")

    # Detection mode options
    parser.add_argument("--mode", type=str, default="all", choices=["all", "objects", "faces", "expressions"],
                        help="Detection mode: all (default), objects, faces, or expressions")

    parser.add_argument("--width", type=int, default=None, help="Force capture width")
    parser.add_argument("--height", type=int, default=None, help="Force capture height")
    parser.add_argument("--dshow", action="store_true", help="Use CAP_DSHOW backend")

    parser.add_argument("--show", action="store_true", default=True, help="Show output window")
    parser.add_argument("--no-show", dest="show", action="store_false", help="Disable window display")
    parser.add_argument("--save", action="store_true", help="Save annotated image")
    parser.add_argument("--record", type=str, default=None, help="Save video to path")

    parser.add_argument("--source", type=int, default=0, help="Webcam index")
    parser.add_argument("--fullscreen", action="store_true", help="Start in fullscreen mode")

    args = parser.parse_args()

    # Build detector
    detector = YoloDetector(
        weights=args.model,
        device=args.device,
        half=(not args.no_half),
        imgsz=args.imgsz,
        conf=args.conf,
    )

    # Build face detector
    face_detector = SimpleFaceDetector()

    # Build expression detector
    expression_detector = FacialExpressionDetector()

    # Routes
    if args.image:
        analyze_image(
            args.image,
            detector=detector,
            face_detector=face_detector,
            expression_detector=expression_detector,
            detection_mode=args.mode,
            show=args.show,
            save=args.save,
            save_path=None,
        )
    elif args.camera:
        analyze_stream(
            detector=detector,
            face_detector=face_detector,
            expression_detector=expression_detector,
            detection_mode=args.mode,
            source=args.source,
            camera=True,
            show=args.show,
            width=args.width,
            height=args.height,
            face_interval=max(1, int(args.face_interval)),
            expression_interval=max(1, int(args.expression_interval)),
            record_path=args.record,
            use_dshow=args.dshow,
            fullscreen=args.fullscreen,
        )
    else:
        analyze_stream(
            detector=detector,
            face_detector=face_detector,
            expression_detector=expression_detector,
            detection_mode=args.mode,
            source=args.video,
            camera=False,
            show=args.show,
            width=args.width,
            height=args.height,
            face_interval=max(1, int(args.face_interval)),
            expression_interval=max(1, int(args.expression_interval)),
            record_path=args.record,
            use_dshow=False,
            fullscreen=args.fullscreen,
        )

if __name__ == "__main__":
    main()