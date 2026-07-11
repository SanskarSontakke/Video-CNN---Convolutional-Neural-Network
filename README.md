# Video CNN – Convolutional Neural Network

An educational object detection system built with **FastAPI** and **PyTorch**. Implements a custom CNN from scratch to understand the fundamentals of convolutional neural networks, alongside pre-trained YOLO models. Real-time WebSocket-based detection with a web frontend.

## What it does

This project provides a complete object detection pipeline: a FastAPI backend that serves real-time video inference through WebSockets, multiple detection models (custom CNN, YOLO Nano, YOLO Large), and a web UI for interacting with the system. You can select models on the fly, stream video from your webcam, and see bounding boxes drawn in real time.

## Why I built it

To learn how convolutional neural networks work by implementing a YOLO-like detector from scratch. The project combines that educational effort with practical, pre-trained models to create a working end-to-end system.

## Tech stack

- **Backend**: FastAPI, PyTorch, Ultralytics YOLO, HuggingFace Transformers
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Protocol**: Secure WebSocket (wss://)

## Getting started

**Clone the repository:**
```bash
git clone https://github.com/SanskarSontakke/Video-CNN---Convolutional-Neural-Network.git
cd Video-CNN---Convolutional-Neural-Network
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Generate SSL certificates** (required for camera access):
```bash
python generate_cert.py
```

**Start the server:**
```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

**Open the frontend:**
Navigate to the `static/index.html` file in your browser (or serve it via a simple HTTP server). The page will auto-connect to `wss://localhost:8443/ws/detect`.

## How it works

**Custom CNN Architecture** (in `model.py`):
- Input: 224×224 RGB image
- Output: 7×7 grid with bounding box predictions
- Inspired by YOLO v1 but simplified for clarity
- Trains from scratch on the "Indoor Object Detection" dataset (10 classes)

**Pre-trained Models**:
- YOLO Nano (yolov8s-worldv2.pt) – ultra-fast inference
- YOLO Large (yolov8x-worldv2.pt) – balanced speed and accuracy

**Backend Flow**:
1. WebSocket connection established from client
2. Video frames sent as base64-encoded JPEG
3. Selected model runs inference on GPU/CPU
4. Bounding boxes returned to client
5. Frontend renders boxes on canvas in real time

**Training** (`train_model.py`):
Standalone script to train the custom CNN on the Indoor Object Detection dataset. Downloads data from Kaggle, parses YOLO annotations, and saves checkpoints.

## Results / status

Working demo with real-time detection at ~20–30 FPS (depends on hardware and model selection). The custom CNN converges but is slower than pre-trained models; included as a learning tool rather than a production detector.

## License

MIT © 2026 Sanskar Sontakke
