import os
import numpy as np
from PIL import Image
from typing import List, Dict, Union, Tuple, Any
from ultralytics import YOLO
from ..utils.logger import setup_logger
from ..utils.config import Config

logger = setup_logger("inference")

class SignLanguagePredictor:
    """Production predictor serving YOLOv8 models for classification or detection."""

    def __init__(self, model_path: str, config: Config):
        """Initializes the predictor with model weights.
        
        Args:
            model_path: Path to the trained YOLO model (e.g. .pt or .onnx file).
            config: Configuration settings.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
            
        logger.info(f"Loading inference model: {model_path}")
        self.model = YOLO(model_path)
        self.config = config
        self.task = self.config.task.lower()
        self.confidence_threshold = self.config.api.confidence_threshold
        
        # Get class names from model metadata
        self.class_names = self.model.names
        logger.info(f"Loaded model with {len(self.class_names)} classes.")

    def _crop_center(self, img: Union[str, Image.Image, np.ndarray]) -> Union[Image.Image, np.ndarray]:
        """Crops the center square from large images to reduce background noise for classification."""
        try:
            if isinstance(img, str):
                if not os.path.exists(img):
                    return img
                pil_img = Image.open(img).convert("RGB")
                w, h = pil_img.size
                if w > 300 or h > 300:
                    box_size = min(224, min(w, h))
                    start_x = (w - box_size) // 2
                    start_y = (h - box_size) // 2
                    return pil_img.crop((start_x, start_y, start_x + box_size, start_y + box_size))
                return pil_img
            elif isinstance(img, Image.Image):
                w, h = img.size
                if w > 300 or h > 300:
                    box_size = min(224, min(w, h))
                    start_x = (w - box_size) // 2
                    start_y = (h - box_size) // 2
                    return img.crop((start_x, start_y, start_x + box_size, start_y + box_size))
            elif isinstance(img, np.ndarray):
                h, w = img.shape[:2]
                if w > 300 or h > 300:
                    box_size = min(224, min(w, h))
                    start_x = (w - box_size) // 2
                    start_y = (h - box_size) // 2
                    return img[start_y:start_y+box_size, start_x:start_x+box_size]
        except Exception as e:
            logger.warning(f"Failed to crop center: {str(e)}")
        return img

    def predict(self, source: Union[str, Image.Image, np.ndarray]) -> Dict[str, Any]:
        """Runs model inference on the input image source.
        
        Args:
            source: Image path, PIL Image, or Numpy array (OpenCV frame).
            
        Returns:
            Dict containing predictions and metadata.
        """
        # Apply center cropping for classification task to filter background noise
        processed_source = source
        if self.task == "classify":
            processed_source = self._crop_center(source)

        results = self.model.predict(
            processed_source, 
            conf=self.confidence_threshold, 
            imgsz=self.config.model.img_size,
            verbose=False
        )
        
        if not results:
            return {"predictions": [], "task": self.task}
            
        result = results[0]
        predictions = []

        if self.task == "classify":
            # Image classification
            probs = result.probs
            if probs is not None:
                top5_indices = probs.top5
                top5_confidences = probs.top5conf.tolist()
                
                # Format classification output
                for idx, conf in zip(top5_indices, top5_confidences):
                    predictions.append({
                        "label": self.class_names[idx],
                        "confidence": float(conf),
                        "class_id": int(idx)
                    })
        else:
            # Object detection
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    xyxy = box.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = self.class_names[cls_id]
                    
                    predictions.append({
                        "label": label,
                        "confidence": conf,
                        "class_id": cls_id,
                        "box": {
                            "xmin": int(xyxy[0]),
                            "ymin": int(xyxy[1]),
                            "xmax": int(xyxy[2]),
                            "ymax": int(xyxy[3])
                        }
                    })

        return {
            "predictions": predictions,
            "task": self.task,
            "image_size": {
                "width": result.orig_shape[1],
                "height": result.orig_shape[0]
            }
        }

    def draw_predictions(self, image: np.ndarray, predictions: List[Dict[str, Any]]) -> np.ndarray:
        """Helper to overlay predictions onto an OpenCV image (numpy array).
        
        Args:
            image: Image in BGR format (OpenCV).
            predictions: List of dict prediction results from self.predict.
            
        Returns:
            np.ndarray: Image with overlays.
        """
        import cv2
        
        annotated_image = image.copy()
        
        if self.task == "classify":
            # For classification, write the top class at the top-left of the image
            if predictions:
                top_pred = predictions[0]
                text = f"{top_pred['label']} ({top_pred['confidence']:.2f})"
                cv2.putText(
                    annotated_image, 
                    text, 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, 
                    (0, 255, 0), 
                    2, 
                    cv2.LINE_AA
                )
        else:
            # For detection, draw bounding boxes
            for pred in predictions:
                box = pred["box"]
                xmin, ymin, xmax, ymax = box["xmin"], box["ymin"], box["xmax"], box["ymax"]
                label = pred["label"]
                conf = pred["confidence"]
                
                # Draw box
                cv2.rectangle(annotated_image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                
                # Draw label background
                text = f"{label} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated_image, (xmin, ymin - h - 5), (xmin + w, ymin), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(
                    annotated_image, 
                    text, 
                    (xmin, ymin - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, 
                    (0, 0, 0), 
                    1, 
                    cv2.LINE_AA
                )
                
        return annotated_image
