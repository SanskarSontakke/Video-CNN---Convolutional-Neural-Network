"""
FastAPI Backend for Real-time Object Detection with Training Support

This server provides:
- WebSocket endpoint for real-time detection
- Training API endpoints for model training
- Data collection and annotation endpoints
- Built-in HTML frontend (no React needed)

Run with: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import asyncio
import base64
import io
import json
import os
import random
import threading
from typing import Optional, Dict, Any, List
from dataclasses import asdict

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import torchvision

# YOLO-World - Open Vocabulary Detection (Best for Custom Indoor Objects)
from ultralytics import YOLO



from model import SimpleCNNObjectDetector, create_model, IndoorObjectDetector, create_indoor_model
from dataset import ObjectDetectionDataset
from trainer import Trainer, TrainingConfig, TrainingProgress, run_training


# ===============================================================
# CONFIGURATION
# ===============================================================

# Current Model Mode
CURRENT_MODEL_MODE = "yolo_large"

# Model Options
MODELS = {
    "yolo_nano": {
        "name": "yolov8s-worldv2.pt",   # Nano version (Ultra Fast) - Switched to Small due to availability
        "desc": "⚡ Ultra Fast",
        "type": "yolo",
        "conf": 0.50, # Lowered to catch more objects
        "imgsz": 640
    },
    "yolo_large": {
        "name": "yolov8x-worldv2.pt",   # Extra Large version
        "desc": "🚀 Fast + Accurate",
        "type": "yolo",
        "conf": 0.70,
        "imgsz": 640
    },
    }

USE_YOLO_WORLD = True
YOLO_MODEL = None

CONFIDENCE_THRESHOLD = 0.10

# Custom Vocabulary (text prompts for open-vocabulary detection)
CUSTOM_CLASSES = [
    'person'
]



# Paths - use absolute paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
TRAINING_DATA_DIR = os.path.join(SCRIPT_DIR, "training_data")
ANNOTATIONS_FILE = os.path.join(TRAINING_DATA_DIR, "annotations.json")

# Device configuration
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CUDA NOT DETECTED - FORCING CPU (User Hardware has 3060 but PyTorch/CUDA lib missing)")
    print("   Please install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    DEVICE = torch.device("cpu")

# ===============================================================
# FASTAPI APP SETUP
# ===============================================================

app = FastAPI(
    title="Object Detection API",
    description="Real-time object detection with training support",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
STATIC_DIR = os.path.join(SCRIPT_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)

# Root endpoint to serve HTML frontend
@app.get("/")
async def serve_frontend():
    """Serve the HTML frontend."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

# Mount static files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ===============================================================
# GLOBAL STATE
# ===============================================================

# Model instance
model: Optional[SimpleCNNObjectDetector] = None
model_trained = False

# Training state
trainer: Optional[Trainer] = None
training_thread: Optional[threading.Thread] = None
training_progress: Optional[TrainingProgress] = None
training_history: List[Dict] = []

# Connected WebSocket clients for training updates
training_clients: List[WebSocket] = []

# ===============================================================
# API ENDPOINTS
# ===============================================================

class ModelSwitchRequest(BaseModel):
    mode: str  # 'yolo_nano', 'yolo_large', or 'grounding_dino'

@app.get("/list_models")
async def list_models():
    """List all available models."""
    return {
        "models": [
            {"id": k, "desc": v["desc"], "type": v["type"]} 
            for k, v in MODELS.items()
        ],
        "current": CURRENT_MODEL_MODE
    }

@app.post("/switch_model")
async def switch_model(request: ModelSwitchRequest):
    """Switch between detection models."""
    global CURRENT_MODEL_MODE, YOLO_MODEL, model_trained
    
    if request.mode not in MODELS:
        return JSONResponse(status_code=400, content={"error": f"Invalid mode. Use one of: {list(MODELS.keys())}"})
    
    if request.mode == CURRENT_MODEL_MODE:
        return {"status": "success", "message": f"Already running {MODELS[request.mode]['desc']}"}

    # Clear previous models to free VRAM
    YOLO_MODEL = None
    torch.cuda.empty_cache()

    CURRENT_MODEL_MODE = request.mode
    print(f"🔄 Switching to {MODELS[request.mode]['desc']}...")
    
    # Reload model
    initialize_model()
    
    return {"status": "success", "message": f"Switched to {MODELS[request.mode]['desc']}", "mode": request.mode}


class AnnotationRequest(BaseModel):
    filename: str
    annotations: List[Dict[str, Any]]

class TrainingRequest(BaseModel):
    num_epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 0.001
    num_workers: int = 0  # Number of parallel data loading workers

# ===============================================================
# MODEL INITIALIZATION
# ===============================================================

def initialize_model():
    """
    Initialize the object detection model based on the current configuration mode.
    
    This function:
    1. Selects the model configuration from the MODELS dictionary.
    2. Loads the specific YOLOv8-World model (Nano or Large).
    3. Applies a patch to torch.load to handle safe loading of Ultralytics weights.
    4. Sets the custom vocabulary (e.g., 'person') for the model.
    5. Moves the model to the GPU if CUDA is available.
    """
    global model, model_trained, YOLO_MODEL
    
    config = MODELS[CURRENT_MODEL_MODE]
    model_type = config.get("type", "yolo")
    
    print(f"Initializing {config['desc']} on device: {DEVICE}")
    
    if model_type == "yolo":
        # Load YOLO-World Model
        print(f"🚀 Loading {config['name']}...")
        print("   ⚡ Open Vocabulary Detection Enabled")
        
        try:
            # Handle PyTorch 2.6+ security changes (weights_only=True default)
            # which blocks loading of complex YOLO/Ultralytics objects.
            import functools

            original_load = torch.load
            @functools.wraps(original_load)
            def patched_load(*args, **kwargs):
                if 'weights_only' not in kwargs:
                    kwargs['weights_only'] = False
                return original_load(*args, **kwargs)
            
            # Temporary monkeypatch
            torch.load = patched_load
            try:
                YOLO_MODEL = YOLO(config["name"])
            finally:
                torch.load = original_load

            print(f"📝 Setting custom vocabulary: {CUSTOM_CLASSES}")
            YOLO_MODEL.set_classes(CUSTOM_CLASSES)
            
            if str(DEVICE) == "cuda":
                print("🎯 Moving model to GPU...")
                YOLO_MODEL.to("cuda")
            
            model_trained = True
            print(f"✅ {config['name']} loaded successfully!")
                
        except Exception as e:
            print(f"❌ Failed to load YOLO: {e}")
            raise e
            





@app.on_event("startup")
async def startup_event():
    """
    FastAPI startup event handler.
    
    Triggered when the server starts. It ensures:
    1. The initial object detection model is loaded.
    2. Necessary directories for training data and checkpoints are created.
    """
    initialize_model()
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)



# ===============================================================
# IMAGE PROCESSING
# ===============================================================

def decode_base64_image(base64_string: str) -> Image.Image:
    """Decode base64 image string to PIL Image."""
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess image for model input."""
    image = image.resize((INPUT_SIZE, INPUT_SIZE))
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.transpose(image_array, (2, 0, 1))
    tensor = torch.from_numpy(image_array).unsqueeze(0)
    return tensor.to(DEVICE)


# ===============================================================
# DETECTION LOGIC
# ===============================================================

def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two boxes.
    Boxes are in format [x, y, width, height] where x,y is top-left corner.

    IoU = Area of Intersection / Area of Union
    """
    # Convert to [x1, y1, x2, y2] format for easier overlap calculation
    x1_1, y1_1 = box1[0], box1[1]
    x2_1, y2_1 = box1[0] + box1[2], box1[1] + box1[3]
    
    x1_2, y1_2 = box2[0], box2[1]
    x2_2, y2_2 = box2[0] + box2[2], box2[1] + box2[3]
    
    # Calculate intersection coordinates
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    # Check if there is an intersection
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def non_maximum_suppression(detections, iou_threshold=0.4):
    """
    Apply Non-Maximum Suppression (NMS) to filter overlapping detections.

    NMS is a post-processing step to remove duplicate bounding boxes for the same object.
    
    Logic:
    1. Sort all detections by confidence score (highest to lowest).
    2. Pick the detection with the highest confidence as "best".
    3. Compare "best" with all other detections.
    4. Remove any detection that overlaps significantly (IoU > threshold) with "best".
    5. Repeat until no detections remain.
    
    Args:
        detections: List of detection dicts with 'bbox' and 'confidence'
        iou_threshold: Overlap threshold. Boxes with IoU > this are suppressed.
    
    Returns:
        Filtered list of unique detections
    """
    if len(detections) == 0:
        return []
    
    # 1. Sort by confidence (highest first)
    sorted_dets = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    keep = []
    while sorted_dets:
        # 2. Keep the highest confidence detection
        best = sorted_dets.pop(0)
        keep.append(best)
        
        # 3. Remove detections that overlap too much with the kept one
        remaining = []
        for det in sorted_dets:
            iou = calculate_iou(best['bbox'], det['bbox'])
            # If IoU is low, it's likely a different object, so keep it for next round
            if iou < iou_threshold:
                remaining.append(det)
        
        sorted_dets = remaining
    
    return keep


def generate_dummy_detection(image_width: int, image_height: int) -> dict:
    """Generate random bounding box for dummy mode (before model is trained)."""
    box_width = random.uniform(0.1, 0.3) * image_width
    box_height = random.uniform(0.1, 0.3) * image_height
    x = random.uniform(0, image_width - box_width)
    y = random.uniform(0, image_height - box_height)
    
    # Pick a random indoor object label
    label = random.choice(CLASS_LABELS)
    
    return {
        "detections": [
            {
                "bbox": [int(x), int(y), int(box_width), int(box_height)],
                "label": label,
                "confidence": random.uniform(0.7, 0.99)
            }
        ],
        "model_trained": False,
        "dummy_mode": True
    }



def run_inference(image: Image.Image) -> dict:
    """
    Run object detection inference on the provided image using the active model.
    
    Supports:
    1. YOLO-World: High-performance open-vocabulary detection.
    2. Custom CNN: Educational model trained from scratch.
    3. Dummy Mode: Random detections for UI testing when no model is loaded.

    Args:
        image (Image.Image): The input PIL image to analyze.
        
    Returns:
        dict: A dictionary containing:
            - detections (list): List of detected objects with bbox, label, and confidence.
            - model_trained (bool): Flag indicating if a model is successfully loaded.
            - dummy_mode (bool): Flag indicating if dummy detections are being used (fallback).
    """
    global model, model_trained, YOLO_MODEL, CURRENT_MODEL_MODE
    
    config = MODELS[CURRENT_MODEL_MODE]
    model_type = config.get("type", "yolo")
    original_width, original_height = image.size
    
    # If model not trained/loaded, return dummy detection
    if not model_trained:
        return generate_dummy_detection(original_width, original_height)
    
    # ========== YOLO-WORLD INFERENCE ==========
    if model_type == "yolo" and YOLO_MODEL is not None:
        # Run inference using Ultralytics YOLO API
        results = YOLO_MODEL(image, 
                           conf=config['conf'], 
                           imgsz=config['imgsz'],
                           device='cuda' if str(DEVICE) == "cuda" else 'cpu', 
                           verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get coordinates in [x1, y1, x2, y2] format
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls_id = int(box.cls[0].item())
                label = result.names[cls_id]
                
                width = x2 - x1
                height = y2 - y1
                
                detections.append({
                    "bbox": [int(x1), int(y1), int(width), int(height)],
                    "label": label,
                    "confidence": round(conf, 3)
                })
        
        return {
            "detections": detections,
            "model_trained": True,
            "dummy_mode": False
        }
    

    
    # Fallback: no model loaded
    # NOTE: The custom model inference block below is currently unreachable
    # because CURRENT_MODEL_MODE defaults to YOLO and model_trained prevents execution if false.
    # To use the custom model, one would need to switch mode/logic to support 'custom' type.
    return generate_dummy_detection(original_width, original_height)

    
    # ========== CUSTOM MODEL INFERENCE ==========
    # This block handles inference for the educational SimpleCNNObjectDetector
    input_tensor = preprocess_image(image)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    # Decode raw grid output to bounding boxes
    predictions = model.decode_predictions(output, CONFIDENCE_THRESHOLD)
    
    detections = []
    for pred in predictions[0]:
        bbox = pred["bbox"]

        # Convert relative (0-1) coordinates to absolute pixels
        center_x = max(0.0, min(1.0, bbox[0])) * original_width
        center_y = max(0.0, min(1.0, bbox[1])) * original_height
        width = max(0.01, min(1.0, bbox[2])) * original_width
        height = max(0.01, min(1.0, bbox[3])) * original_height

        x = center_x - width / 2
        y = center_y - height / 2

        # Clamp to image boundaries
        x = max(0, min(x, original_width - width))
        y = max(0, min(y, original_height - height))
        
        # Filter out very small or very large boxes (often noise)
        if width < 20 or height < 20:
            continue
        if (width / original_width) > 0.95 and (height / original_height) > 0.95:
            continue
        
        detections.append({
            "bbox": [int(x), int(y), int(width), int(height)],
            "label": pred["label"],
            "confidence": round(pred["confidence"], 3)
        })
    
    # Apply NMS to remove duplicate boxes
    filtered_detections = non_maximum_suppression(detections, iou_threshold=0.4)
    
    return {
        "detections": filtered_detections,
        "model_trained": True,
        "dummy_mode": False
    }





# ===============================================================
# API ENDPOINTS - HEALTH & STATUS
# ===============================================================

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "model": "SimpleCNNObjectDetector",
        "model_trained": model_trained,
        "device": str(DEVICE)
    }


@app.get("/health")
async def health():
    """Detailed health check."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_trained": model_trained,
        "device": str(DEVICE),
        "grid_size": GRID_SIZE,
        "num_classes": NUM_CLASSES,
        "training_in_progress": trainer is not None and trainer.is_training
    }


# ===============================================================
# API ENDPOINTS - DATA COLLECTION
# ===============================================================

@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload an image for training data."""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Generate unique filename
        import uuid
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(TRAINING_DATA_DIR, filename)
        
        # Save image
        image.save(filepath)
        
        return {"success": True, "filename": filename, "size": image.size}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/capture-frame")
async def capture_frame(data: dict):
    """Save a captured webcam frame for training."""
    try:
        image_data = data.get("image")
        if not image_data:
            raise HTTPException(status_code=400, detail="No image data provided")
        
        image = decode_base64_image(image_data)
        
        # Generate unique filename
        import uuid
        filename = f"frame_{uuid.uuid4().hex[:8]}.jpg"
        filepath = os.path.join(TRAINING_DATA_DIR, filename)
        
        # Resize to standard size and save
        image = image.resize((640, 480))
        image.save(filepath)
        
        return {"success": True, "filename": filename, "size": image.size}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/save-annotation")
async def save_annotation(request: AnnotationRequest):
    """Save annotation for an image."""
    try:
        # Load existing annotations
        annotations = {"images": []}
        if os.path.exists(ANNOTATIONS_FILE):
            with open(ANNOTATIONS_FILE, "r") as f:
                annotations = json.load(f)
        
        # Find or create entry for this image
        found = False
        for img in annotations["images"]:
            if img["filename"] == request.filename:
                img["annotations"] = request.annotations
                found = True
                break
        
        if not found:
            annotations["images"].append({
                "filename": request.filename,
                "annotations": request.annotations
            })
        
        # Save annotations
        with open(ANNOTATIONS_FILE, "w") as f:
            json.dump(annotations, f, indent=2)
        
        return {"success": True, "total_images": len(annotations["images"])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/training-data")
async def get_training_data():
    """Get list of training images and annotations."""
    try:
        images = []
        
        # Get all images in training directory
        if os.path.exists(TRAINING_DATA_DIR):
            for f in os.listdir(TRAINING_DATA_DIR):
                if f.endswith(('.jpg', '.jpeg', '.png')):
                    images.append({"filename": f, "annotations": []})
        
        # Load annotations if they exist
        if os.path.exists(ANNOTATIONS_FILE):
            with open(ANNOTATIONS_FILE, "r") as f:
                annotations = json.load(f)
            
            # Merge annotations with images
            for img in images:
                for ann_img in annotations.get("images", []):
                    if ann_img["filename"] == img["filename"]:
                        img["annotations"] = ann_img["annotations"]
                        break
        
        annotated_count = sum(1 for img in images if img["annotations"])
        
        return {
            "images": images,
            "total": len(images),
            "annotated": annotated_count
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/training-image/{filename}")
async def get_training_image(filename: str):
    """Get a training image as base64."""
    try:
        filepath = os.path.join(TRAINING_DATA_DIR, filename)
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="Image not found")
        
        with open(filepath, "rb") as f:
            image_data = base64.b64encode(f.read()).decode()
        
        return {"filename": filename, "image": f"data:image/jpeg;base64,{image_data}"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))




# ===============================================================
# API ENDPOINTS - TRAINING
# ===============================================================

# ===============================================================
# AUTO-ANNOTATION HELPER
# ===============================================================

def auto_annotate_images():
    """
    Automatically annotate unannotated images in the training directory.
    Uses the current model for pseudo-labeling if trained, 
    otherwise falls back to a default center box.
    """
    global model, model_trained
    
    # Ensure directories and files exist
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)
    
    # Load existing annotations
    annotations = {"images": []}
    if os.path.exists(ANNOTATIONS_FILE):
        try:
            with open(ANNOTATIONS_FILE, "r") as f:
                annotations = json.load(f)
        except Exception:
            pass
            
    # Create mapping for existing annotations
    ann_mapping = {img["filename"]: img for img in annotations["images"]}
    
    # Get all images on disk
    valid_extensions = ('.jpg', '.jpeg', '.png')
    disk_images = [f for f in os.listdir(TRAINING_DATA_DIR) if f.lower().endswith(valid_extensions)]
    
    changed = False
    new_annotations_count = 0
    
    for filename in disk_images:
        # Check if image needs annotation (missing from JSON or has empty annotations)
        needs_annotation = False
        if filename not in ann_mapping:
            needs_annotation = True
        elif not ann_mapping[filename].get("annotations"):
            needs_annotation = True
            
        if needs_annotation:
            generated_anns = []
            
            # Case 1: Use model for pseudo-labeling if trained
            if model_trained and model is not None:
                try:
                    filepath = os.path.join(TRAINING_DATA_DIR, filename)
                    img = Image.open(filepath).convert("RGB")
                    results = run_inference(img)
                    
                    # Convert results to the annotation format
                    for det in results.get("detections", []):
                        generated_anns.append({
                            "x": det["bbox"][0],
                            "y": det["bbox"][1],
                            "width": det["bbox"][2],
                            "height": det["bbox"][3],
                            "label": det["label"]
                        })
                except Exception as e:
                    print(f"Error pseudo-labeling {filename}: {e}")
            
            # Case 2: Fallback to centered bounding box (Human detection)
            # Use a centered box covering ~60% of the image - typical webcam human position
            if not generated_anns:
                try:
                    filepath = os.path.join(TRAINING_DATA_DIR, filename)
                    img = Image.open(filepath)
                    w, h = img.size
                    
                    # Centered bounding box covering 60% of image
                    # This represents where a human typically appears in webcam images
                    box_w = int(w * 0.6)
                    box_h = int(h * 0.8)  # Taller for human proportions
                    x = int((w - box_w) / 2)
                    y = int((h - box_h) / 2)
                    
                    generated_anns.append({
                        "x": x,
                        "y": y,
                        "width": box_w,
                        "height": box_h,
                        "label": "Human"
                    })
                except Exception as e:
                    print(f"Error fallback labeling {filename}: {e}")


            
            if generated_anns:
                if filename in ann_mapping:
                    ann_mapping[filename]["annotations"] = generated_anns
                else:
                    new_entry = {"filename": filename, "annotations": generated_anns}
                    annotations["images"].append(new_entry)
                    ann_mapping[filename] = new_entry
                changed = True
                new_annotations_count += 1

    if changed:
        # Save updated annotations
        with open(ANNOTATIONS_FILE, "w") as f:
            json.dump(annotations, f, indent=2)
            
    return new_annotations_count

# ===============================================================
# API ENDPOINTS - TRAINING
# ===============================================================

def training_progress_callback(progress: TrainingProgress):
    """Callback to update training progress."""
    global training_progress
    training_progress = progress


@app.post("/api/train/start")
async def start_training(request: TrainingRequest):
    """Start model training in background."""
    return await _start_training_logic(
        request.num_epochs, request.batch_size, request.learning_rate, request.num_workers
    )


@app.post("/api/train/one-click")
async def one_click_training(request: TrainingRequest):
    """
    One-click operation:
    1. Auto-annotate unannotated images
    2. Start training
    """
    # 1. Auto-annotate
    new_anns = auto_annotate_images()
    
    # 2. Start training
    result = await _start_training_logic(
        request.num_epochs, request.batch_size, request.learning_rate, request.num_workers
    )
    result["auto_annotations_added"] = new_anns
    result["message"] = f"Auto-annotated {new_anns} images and started training."
    
    return result


async def _start_training_logic(num_epochs: int, batch_size: int, learning_rate: float, num_workers: int = 0):
    """Helper to share training start logic."""
    global trainer, training_thread, model, model_trained, training_history
    
    # Check if already training
    if trainer is not None and trainer.is_training:
        raise HTTPException(status_code=400, detail="Training already in progress")
    
    # Check for training data
    if not os.path.exists(ANNOTATIONS_FILE):
        raise HTTPException(status_code=400, detail="No training data available. Add images first.")
    
    # Load and check dataset
    with open(ANNOTATIONS_FILE, "r") as f:
        annotations = json.load(f)
    
    annotated_images = [img for img in annotations.get("images", []) if img.get("annotations")]
    if len(annotated_images) < 5:
        # For one-click, if we have images but not enough annotated, auto_annotate should have helped.
        # If still < 5, maybe there are fewer than 5 images total.
        raise HTTPException(
            status_code=400, 
            detail=f"Need at least 5 annotated images. Currently have {len(annotated_images)}."
        )
    
    # Create config
    config = TrainingConfig(
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        grid_size=GRID_SIZE,
        num_classes=NUM_CLASSES,
        checkpoint_dir=CHECKPOINT_DIR
    )
    
    # Create fresh model for training
    model = create_model(grid_size=GRID_SIZE, num_classes=NUM_CLASSES)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        device=DEVICE,
        progress_callback=training_progress_callback
    )
    
    # Create dataset
    dataset = ObjectDetectionDataset(
        data_dir=TRAINING_DATA_DIR,
        annotations_file=ANNOTATIONS_FILE,
        grid_size=GRID_SIZE,
        num_classes=NUM_CLASSES
    )
    
    # Use multi-worker data loading for faster training
    # pin_memory=True for faster GPU transfer when using CUDA
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=DEVICE.type == "cuda"
    )
    
    # Run training in background thread
    def train_worker():
        global model_trained, training_history
        try:
            results = trainer.train(dataloader)
            training_history = results.get("history", [])
            model_trained = True
            model.eval()
            print("Training completed successfully!")
        except Exception as e:
            print(f"Training failed: {e}")
    
    training_thread = threading.Thread(target=train_worker)
    training_thread.start()
    
    return {
        "success": True,
        "message": "Training started",
        "dataset_size": len(dataset)
    }


@app.post("/api/train/stop")
async def stop_training():
    """Stop training gracefully."""
    global trainer
    
    if trainer is None or not trainer.is_training:
        raise HTTPException(status_code=400, detail="No training in progress")
    
    trainer.stop()
    return {"success": True, "message": "Training stop requested"}


@app.get("/api/train/status")
async def get_training_status():
    """Get current training status and progress."""
    global trainer, training_progress, training_history
    
    is_training = trainer is not None and trainer.is_training
    
    response = {
        "is_training": is_training,
        "model_trained": model_trained,
        "history": training_history
    }
    
    if training_progress:
        response["progress"] = asdict(training_progress)
    
    return response


@app.get("/api/checkpoints")
async def list_checkpoints():
    """List available model checkpoints."""
    checkpoints = []
    
    if os.path.exists(CHECKPOINT_DIR):
        for f in os.listdir(CHECKPOINT_DIR):
            if f.endswith(".pth"):
                path = os.path.join(CHECKPOINT_DIR, f)
                checkpoints.append({
                    "filename": f,
                    "path": path,
                    "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2)
                })
    
    return {"checkpoints": checkpoints}


@app.post("/api/load-checkpoint")
async def load_checkpoint(data: dict):
    """Load a specific checkpoint."""
    global model, model_trained
    
    filename = data.get("filename")
    if not filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    path = os.path.join(CHECKPOINT_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    
    try:
        checkpoint = torch.load(path, map_location=DEVICE)
        model = create_model(grid_size=GRID_SIZE, num_classes=NUM_CLASSES)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()
        model_trained = True
        
        return {"success": True, "message": f"Loaded checkpoint: {filename}"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ===============================================================
# WEBSOCKET - DETECTION
# ===============================================================

@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """WebSocket endpoint for real-time object detection."""
    await websocket.accept()
    print("Detection WebSocket client connected")
    
    try:
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                image_data = message.get("image", data)
                image = decode_base64_image(image_data)
                results = run_inference(image)
                await websocket.send_json(results)
                
            except json.JSONDecodeError:
                try:
                    image = decode_base64_image(data)
                    results = run_inference(image)
                    await websocket.send_json(results)
                except Exception as e:
                    await websocket.send_json({"error": str(e), "detections": []})
            except Exception as e:
                await websocket.send_json({"error": str(e), "detections": []})
    
    except WebSocketDisconnect:
        print("Detection WebSocket client disconnected")


# ===============================================================
# WEBSOCKET - TRAINING PROGRESS
# ===============================================================

@app.websocket("/ws/training")
async def websocket_training(websocket: WebSocket):
    """WebSocket endpoint for training progress updates."""
    await websocket.accept()
    training_clients.append(websocket)
    print("Training WebSocket client connected")
    
    try:
        while True:
            # Send progress updates every 500ms
            if training_progress:
                await websocket.send_json(asdict(training_progress))
            else:
                await websocket.send_json({
                    "status": "idle",
                    "model_trained": model_trained
                })
            await asyncio.sleep(0.5)
    
    except WebSocketDisconnect:
        training_clients.remove(websocket)
        print("Training WebSocket client disconnected")


# ===============================================================
# MAIN
# ===============================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("Object Detection Backend Server v2.0")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print("Endpoints:")
    print("  - Detection: ws://localhost:8000/ws/detect")
    print("  - Training:  ws://localhost:8000/ws/training")
    print("  - API:       http://localhost:8000/api/...")
    print("=" * 60)
    
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
