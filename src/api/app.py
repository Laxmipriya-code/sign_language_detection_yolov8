import os
import io
import base64
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from ..utils.config import load_config
from ..utils.logger import setup_logger
from ..inference.predict import SignLanguagePredictor

logger = setup_logger("api_server")

# Load configuration
config = load_config()

# Search for the best model weights
model_path = ""
task = config.task.lower()

# Check for trained weights first
trained_paths = [
    os.path.abspath(os.path.join("runs", "classify" if task == "classify" else "detect", config.project_name, f"{task}_train", "weights", "best.pt")),
    os.path.abspath(os.path.join(config.project_name, f"{task}_train", "weights", "best.pt")),
    os.path.abspath(os.path.join("runs", f"{task}_train", "weights", "best.pt")),
    os.path.abspath(os.path.join("runs", "detect", "train", "weights", "best.pt")),
    os.path.abspath("runs/best.pt")
]

for path in trained_paths:
    if os.path.exists(path):
        model_path = path
        logger.info(f"Trained model found at: {model_path}")
        break

if not model_path:
    # If no trained model found, use base model
    model_name = config.model.model_type
    if task == "classify" and not model_name.endswith("-cls.pt"):
        base = model_name.replace(".pt", "")
        model_name = f"{base}-cls.pt"
    
    model_path = model_name
    logger.warning(f"No trained model weights found. Falling back to default pre-trained weights: {model_path}")

# Initialize predictor
try:
    predictor = SignLanguagePredictor(model_path, config)
except Exception as e:
    logger.error(f"Failed to load predictor: {str(e)}")
    predictor = None

app = FastAPI(
    title="Sign Language Recognition API",
    description="Production-grade API for real-time sign language alphabet detection and classification.",
    version="1.0.0"
)

class FramePayload(BaseModel):
    image: str  # Base64 encoded string: "data:image/jpeg;base64,..."

@app.get("/health")
def health():
    """Returns server and model loading status."""
    return {
        "status": "healthy" if predictor is not None else "degraded",
        "task": config.task,
        "model_loaded": model_path,
        "device": config.model.device
    }

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """Receives an image file and returns bounding boxes/classifications."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server.")
        
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        # Run inference
        results = predictor.predict(image)
        return results
    except Exception as e:
        logger.error(f"Error in image inference: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

@app.post("/predict/frame")
def predict_frame(payload: FramePayload):
    """Receives a base64 encoded image frame and returns predictions.
    
    Optimized for real-time webcam rendering in browser.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server.")
        
    try:
        # Decode base64 image
        header, encoded = payload.image.split(",", 1) if "," in payload.image else ("", payload.image)
        image_data = base64.b64decode(encoded)
        
        # Convert to numpy array (OpenCV format)
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run inference
        results = predictor.predict(frame_rgb)
        return results
    except Exception as e:
        logger.error(f"Error in frame inference: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Frame decoding/inference failed: {str(e)}")

@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    """Receives an uploaded video file, processes it frame-by-frame, and returns the annotated video."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server.")
        
    # Create temporary folders
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)
    
    in_video_path = os.path.join(temp_dir, file.filename)
    out_video_path = os.path.join(temp_dir, f"annotated_{file.filename}")
    
    # Save uploaded file
    with open(in_video_path, "wb") as f:
        f.write(await file.read())
        
    try:
        cap = cv2.VideoCapture(in_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Cannot open uploaded video file.")
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        # Define codec and VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = predictor.predict(frame_rgb)
            
            # Draw predictions on frame
            annotated_frame = predictor.draw_predictions(frame, results["predictions"])
            out.write(annotated_frame)
            
        cap.release()
        out.release()
        
        # Optionally compress with ffmpeg if available
        compressed_path = os.path.join(temp_dir, f"compressed_{file.filename}")
        # Re-encode with libx264 for HTML video tag compatibility
        cmd = f'ffmpeg -y -i "{out_video_path}" -vcodec libx264 -f mp4 "{compressed_path}"'
        res = os.system(cmd)
        
        final_video_path = compressed_path if res == 0 and os.path.exists(compressed_path) else out_video_path
        
        return FileResponse(
            path=final_video_path,
            media_type="video/mp4",
            filename=f"detected_{file.filename}"
        )
    except Exception as e:
        logger.error(f"Error in video processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")

@app.get("/", response_class=HTMLResponse)
def index():
    """Serves the main frontend dashboard."""
    templates_dir = os.path.join(os.path.dirname(__file__), "templates")
    html_path = os.path.join(templates_dir, "index.html")
    
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    else:
        # Fallback index page if file not found
        return HTMLResponse(content="<h1>Index.html not found in templates directory.</h1>")
