# SignSpeak AI - Production-Ready Sign Language Detection & Recognition System

SignSpeak AI is a production-grade, highly modular computer vision pipeline designed for Sign Language Recognition. It supports both **Object Detection** (using YOLOv8-detect on bounding box datasets like Roboflow ASL letters) and **Image Classification** (using YOLOv8-classify on structured local gesture datasets like Indian Sign Language).

It features a robust ML training pipeline, ONNX exporting capabilities, a FastAPI microservice backend, and an interactive, modern web interface with real-time camera tracking, automatic letter transcription, text editing helpers, and Text-to-Speech (TTS) translations.

---

## Key Features

- 🔄 **Unified ML Pipeline**: Configure classification or object detection using a single YAML configuration file.
- 📦 **FastAPI Microservice**: Production serving endpoints with frame decoders, batch image uploads, and video processing.
- 🎨 **Premium Glassmorphic Web UI**: A beautiful dark-theme browser interface for live webcam translation.
- 🎤 **Text-to-Speech (TTS) Integration**: Automatic auditory synthesis of recognized gestures.
- 🐳 **Dockerized Deployment**: Clean multi-stage build containerization for cloud hosting.
- 🧪 **Unit Tests**: Full verification suite using `pytest`.

---

## Directory Structure

```text
sign_language_detection/
├── config/
│   └── config.yaml            # Central configuration file
├── datasets/                  # Split outputs and downloads (auto-generated)
├── logs/                      # Server and training logs (auto-generated)
├── src/                       # Core python library
│   ├── __init__.py
│   ├── api/                   # FastAPI backend and UI templates
│   │   ├── __init__.py
│   │   ├── app.py
│   │   └── templates/
│   │       └── index.html
│   ├── data/                  # Ingestion, formatting and split pipelines
│   │   ├── __init__.py
│   │   └── prepare_data.py
│   ├── inference/             # Model loaders and inference classes
│   │   ├── __init__.py
│   │   └── predict.py
│   ├── models/                # Training, evaluation, and exporting wrappers
│   │   ├── __init__.py
│   │   ├── evaluate.py
│   │   ├── export.py
│   │   └── train.py
│   └── utils/                 # Configuration and logging utilities
│       ├── __init__.py
│       ├── config.py
│       └── logger.py
├── tests/                     # Unit test suite
├── Dockerfile                 # Docker container deployment setup
├── requirements.txt           # Package dependencies
├── run.py                     # Root CLI pipeline runner
└── setup.py                   # Setup script for local module imports
```

---

## Dataset

This project uses the **Indian Sign Language (ISL)** dataset for the image classification pipeline.

**Kaggle Dataset:**
https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl

### Download Instructions

1. Download the dataset from the Kaggle link above.
2. Extract the dataset into the project root directory.
3. The folder structure should look like:

```text
sign_language_detection/
├── Indian/
│   ├── A/
│   ├── B/
│   ├── C/
│   └── ...
├── config/
├── src/
├── run.py
└── requirements.txt
```

After downloading, update the dataset path in `config/config.yaml` if needed:

```yaml
data:
  raw_data_dir: "Indian"
```

>> **Note:**
> The dataset is not included in this repository to keep the repository lightweight.
> Please download it from the Kaggle link above before running the project.

## Getting Started

### 1. Installation
Install the project and its dependencies in editable mode:
```bash
pip install -e .
```

### 2. Configuration (`config/config.yaml`)
You can switch the entire pipeline behaviour by modifying the parameters:
```yaml
task: "classify"                 # "classify" (local dataset) or "detect" (Roboflow)
data:
  raw_data_dir: "Indian"          # Raw local Indian Sign Language dataset
  processed_data_dir: "datasets/indian_split"
model:
  model_type: "yolov8s.pt"        # Base architecture (Nano, Small, Large)
  epochs: 10
  batch_size: 32
  img_size: 224                  # 224 for classification, 640/800 for detection
  device: "cpu"                  # Use "0" to enable CUDA GPU
```

---

## CLI Usage (`run.py`)

The root `run.py` acts as a CLI controller to manage all pipeline steps.

### A. Data Preparation
- **Classification Task**: Automatically splits your local class directories (e.g. `Indian/A`, `Indian/B`, etc.) into `train`/`val`/`test` folders.
  ```bash
  python run.py --mode prepare-data
  ```
  *Tip: Use `--max-images-per-class 100` to quickly sample a smaller dataset for fast testing.*
- **Detection Task**: Automatically connects to Roboflow and downloads the configured version.
  ```bash
  python run.py --mode prepare-data
  ```

### B. Model Training
Train the YOLOv8 model based on your configuration file settings:
```bash
python run.py --mode train --epochs 10
```
*Note: This automatically handles model mappings (e.g. mapping `yolov8s.pt` to `yolov8s-cls.pt` if classification task is active).*

### C. Model Evaluation
Evaluate the trained weights (`best.pt`) on validation splits and save metrics to `metrics.json`:
```bash
python run.py --mode evaluate --model-path sign_language_detection/classify_train/weights/best.pt
```

### D. Model Export
Export PyTorch weights (`.pt`) to high-performance inference weights (like ONNX):
```bash
python run.py --mode export --model-path sign_language_detection/classify_train/weights/best.pt
```

### E. Start API Microservice & Dashboard
Serve the FastAPI endpoints and web dashboard locally:
```bash
python run.py --mode serve
```
*Once running, navigate to **`http://localhost:8000`** in your browser.*

---

## API Documentation

- **`GET /health`**
  Returns details of the server, active task configuration, and loaded model metadata.
- **`POST /predict/image`**
  Accepts a image file payload and returns JSON containing classes and confidence levels.
- **`POST /predict/frame`**
  Optimized for web browsers. Accepts a JSON payload of base64 frame data, runs inference, and returns detected letters and bounding box parameters.
- **`POST /predict/video`**
  Processes uploaded `.mp4` video files frame-by-frame, overlays annotations, and streams back the annotated video file.

---

## Running in Docker

Build the Docker container image:
```bash
docker build -t sign-speak-ai .
```

Run the container:
```bash
docker run -p 8000:8000 sign-speak-ai
```

---

## Unit Testing

Run unit tests via `pytest`:
```bash
pytest tests/
```
