import os
import torch
from ultralytics import YOLO
from ..utils.logger import setup_logger
from ..utils.config import Config

logger = setup_logger("model_training")

class ModelTrainer:
    """Handles training pipelines for YOLOv8 classification and detection models."""

    def __init__(self, config: Config):
        self.config = config

    def train(self, data_path: str) -> str:
        """Starts model training using YOLOv8.
        
        Args:
            data_path: Path to the dataset directory (for classification) or data.yaml (for detection).
        
        Returns:
            str: Path to the trained best.pt weights.
        """
        task = self.config.task.lower()
        model_name = self.config.model.model_type
        
        # Automatically map model name for classification if needed
        if task == "classify" and not model_name.endswith("-cls.pt"):
            # E.g. yolov8s.pt -> yolov8s-cls.pt
            base = model_name.replace(".pt", "")
            model_name = f"{base}-cls.pt"
            logger.info(f"Task is classification. Mapping base model to: {model_name}")
            
        logger.info(f"Initializing YOLO model: {model_name}")
        model = YOLO(model_name)

        # Check device override in config
        device = self.config.model.device
        if device == "0" and not torch.cuda.is_available():
            logger.warning("GPU device requested but CUDA is not available. Falling back to CPU.")
            device = "cpu"
        elif device == "cpu":
            device = "cpu"
        else:
            # Let torch automatically determine if integer or cuda
            try:
                device = int(device)
            except ValueError:
                pass

        logger.info(f"Starting training (task={task}, epochs={self.config.model.epochs}, batch={self.config.model.batch_size}, imgsz={self.config.model.img_size}, device={device})...")

        # Setup training parameters
        train_args = {
            "data": data_path,
            "epochs": self.config.model.epochs,
            "batch": self.config.model.batch_size,
            "imgsz": self.config.model.img_size,
            "device": device,
            "project": self.config.project_name,
            "name": f"{task}_train",
            "exist_ok": True
        }

        # Train model
        results = model.train(**train_args)
        
        # Get path to the best weights
        # YOLO saves runs under {project}/{name}/weights/best.pt
        # Ultralytics defaults to saving runs under runs/{task}/{project}/{name}
        candidate_paths = [
            os.path.join("runs", "classify" if task == "classify" else "detect", self.config.project_name, f"{task}_train", "weights", "best.pt"),
            os.path.join(self.config.project_name, f"{task}_train", "weights", "best.pt"),
            os.path.join("runs", f"{task}_train", "weights", "best.pt"),
        ]
        
        best_weights_path = ""
        for path in candidate_paths:
            if os.path.exists(path):
                best_weights_path = os.path.abspath(path)
                break
                
        if best_weights_path:
            logger.info(f"Training completed. Best weights saved to: {best_weights_path}")
            return best_weights_path
        else:
            logger.warning(f"Could not locate best.pt in any of the candidate paths: {candidate_paths}")
            return ""
