# 🎯 Custom Object Detection System

A real-time multi‑model object detection system built with **FastAPI**, **YOLO‑World**, and **Grounding DINO**. The frontend mimics the Gemini Live UI with a full‑screen video feed, floating controls, and a sleek dark theme.

## 📁 Project Structure

```
Video DQN - Convolutional Neural Network/
├── main.py               # Server, model loading & inference
├── model.py              # Custom CNN model definitions
├── dataset.py            # Dataset handling
├── trainer.py            # Training loop and logic
├── train_model.py        # Standalone training script for Indoor Objects
├── generate_cert.py      # SSL Certificate generator for HTTPS
├── requirements.txt      # Python dependencies
├── static/               # Frontend assets (HTML/CSS/JS)
│   └── index.html        # Gemini‑Live style UI
└── checkpoints/          # Saved model checkpoints
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+ with `pip`
- Node.js 18+ (optional for serving static files via a dev server)

### 1. Generate SSL Certificates
Since the application uses camera access, it requires HTTPS (or localhost). Generate self-signed certificates:

```bash
python generate_cert.py
```
This will create `cert.pem` and `key.pem`.

### 2. Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server (HTTPS on port 8443)
python -m uvicorn main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

The server will be reachable at `https://localhost:8443`.

### Accessing the UI
Open the following file in a browser (or serve it via a simple HTTP server):

```
static/index.html
```

The page will automatically connect to the backend WebSocket at `wss://localhost:8443/ws/detect`.

## 🎮 How to Use
1. **Start the backend** (see above).
2. **Open `index.html`** in a modern browser.
3. Click **Connect** to establish the WebSocket.
4. Use the **model selector** (drop‑up menu) to switch between:
   - **YOLO Nano** – ultra‑fast, lower accuracy.
   - **YOLO Large** – balanced speed/accuracy.
   - **Grounding DINO** – open‑vocabulary detection (slower).
5. Click **Start Detection** to begin streaming video and see bounding boxes drawn in real‑time.

## 🧠 Model Details
- **YOLO‑World** models (`yolov8n-worldv2.pt`, `yolov8x-worldv2.pt`) – custom vocabulary limited to `person` for now.
- **Grounding DINO** (`IDEA-Research/grounding-dino-base`) – uses a text prompt derived from the custom classes list, enabling open‑vocabulary detection.
- **Custom CNN** (`model.py`) - An educational implementation of a YOLO-like architecture trained from scratch.

All models share a common API:
- `GET /list_models` – returns available models and the currently active one.
- `POST /switch_model` – switches the active model on‑the‑fly, clearing GPU memory.

## 🏋️ Standalone Training (Indoor Objects)

To train a custom model on the "Indoor Object Detection" dataset (10 classes) using `train_model.py`:

```bash
python train_model.py
```

This script will:
1. Automatically download the dataset from Kaggle.
2. Parse the YOLO-formatted annotations.
3. Train the `IndoorObjectDetector` (defined in `model.py`).
4. Save checkpoints to `checkpoints/indoor_objects_detector.pth`.

**Classes**: door, openedDoor, cabinetDoor, refrigeratorDoor, window, chair, table, cabinet, sofa, pole.

## 🔧 Configuration
The backend reads the following environment variables (default values shown):

```python
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CUSTOM_CLASSES = ["person"]  # modify to add more classes
```

## 📚 Next Steps
- Add more classes to `CUSTOM_CLASSES` and experiment with open‑vocabulary prompts.
- Fine‑tune Grounding DINO for your specific domain.
- Replace the static HTML UI with a full‑featured React app if desired.

## 🛠 Tech Stack
- **Backend**: FastAPI, PyTorch, Ultralytics YOLO, HuggingFace Transformers
- **Frontend**: Vanilla HTML/CSS/JS (Gemini‑Live aesthetic)
- **Protocol**: Secure WebSocket (`wss://`)

---

Built to explore cutting‑edge object detection models while providing a polished, modern UI. 🚀
