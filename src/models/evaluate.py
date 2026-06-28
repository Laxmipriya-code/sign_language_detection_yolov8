import os
import json
from ultralytics import YOLO
from ..utils.logger import setup_logger
from ..utils.config import Config

logger = setup_logger("model_evaluation")

class ModelEvaluator:
    """Manages model evaluation and metrics tracking."""

    def __init__(self, config: Config):
        self.config = config

    def evaluate(self, model_path: str, data_path: str) -> dict:
        """Evaluates the model on validation or test dataset.
        
        Args:
            model_path: Path to the trained YOLO weight file (.pt).
            data_path: Path to dataset folder (classification) or data.yaml (detection).
            
        Returns:
            dict: Parsed evaluation metrics.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weight file not found at: {model_path}")
            
        logger.info(f"Loading model for evaluation: {model_path}")
        model = YOLO(model_path)

        task = self.config.task.lower()
        logger.info(f"Starting evaluation for task={task} on dataset={data_path}...")

        # Setup evaluation arguments
        val_args = {
            "data": data_path,
            "imgsz": self.config.model.img_size,
            "project": self.config.project_name,
            "name": f"{task}_eval",
            "exist_ok": True
        }

        # Run validation
        metrics = model.val(**val_args)
        
        results_dict = {}
        if task == "classify":
            # Classification metrics
            results_dict = {
                "top1_acc": float(metrics.top1),
                "top5_acc": float(metrics.top5),
                "speed_preprocess_ms": float(metrics.speed['preprocess']),
                "speed_inference_ms": float(metrics.speed['inference']),
                "speed_postprocess_ms": float(metrics.speed['postprocess'])
            }
        else:
            # Detection metrics
            results_dict = {
                "mp": float(metrics.results_dict['metrics/precision(B)']),
                "mr": float(metrics.results_dict['metrics/recall(B)']),
                "map50": float(metrics.results_dict['metrics/mAP50(B)']),
                "map50_95": float(metrics.results_dict['metrics/mAP50-95(B)']),
                "speed_preprocess_ms": float(metrics.speed['preprocess']),
                "speed_inference_ms": float(metrics.speed['inference']),
                "speed_postprocess_ms": float(metrics.speed['postprocess'])
            }

        # Save metrics to JSON file
        out_dir = os.path.join(self.config.project_name, f"{task}_eval")
        os.makedirs(out_dir, exist_ok=True)
        metrics_file = os.path.join(out_dir, "metrics.json")
        
        with open(metrics_file, "w") as f:
            json.dump(results_dict, f, indent=4)
            
        logger.info(f"Evaluation metrics saved to {metrics_file}")
        logger.info(f"Performance summary: {results_dict}")
        
        return results_dict
