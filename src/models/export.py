import os
from ultralytics import YOLO
from ..utils.logger import setup_logger
from ..utils.config import Config

logger = setup_logger("model_export")

class ModelExporter:
    """Manages exporting PyTorch weights (.pt) to inference formats."""

    def __init__(self, config: Config):
        self.config = config

    def export(self, model_path: str, format_type: str = "onnx") -> str:
        """Exports the trained model weights.
        
        Args:
            model_path: Path to PyTorch model weights (.pt).
            format_type: Target export format (e.g. 'onnx', 'tflite', 'openvino').
            
        Returns:
            str: Path of the exported directory or file.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weight file not found at: {model_path}")
            
        logger.info(f"Loading model for export: {model_path}")
        model = YOLO(model_path)

        logger.info(f"Exporting model to format: {format_type}...")
        
        # YOLO export arguments
        # imgsz matches the training resolution
        export_args = {
            "format": format_type,
            "imgsz": self.config.model.img_size,
        }
        
        exported_path = model.export(**export_args)
        logger.info(f"Model exported successfully. Saved to: {exported_path}")
        return exported_path
