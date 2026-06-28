import os
import yaml
from pydantic import BaseModel, Field

class RoboflowConfig(BaseModel):
    workspace: str
    project: str
    version: int
    api_key: str
    export_format: str = "yolov5"

class DataConfig(BaseModel):
    raw_data_dir: str = "Indian"
    processed_data_dir: str = "datasets/indian_split"
    roboflow: RoboflowConfig

class ModelConfig(BaseModel):
    model_type: str = "yolov8s.pt"
    epochs: int = 10
    batch_size: int = 32
    img_size: int = 224
    device: str = "cpu"

class ExportConfig(BaseModel):
    format: str = "onnx"

class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    confidence_threshold: float = 0.25

class Config(BaseModel):
    project_name: str = "sign_language_detection"
    task: str = "classify"  # "detect" or "classify"
    data: DataConfig
    model: ModelConfig
    export: ExportConfig
    api: ApiConfig

def load_config(config_path: str = "config/config.yaml") -> Config:
    """Load configuration from a YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
        
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
        
    return Config(**config_dict)
