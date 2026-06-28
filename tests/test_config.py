import os
import yaml
import pytest
from src.utils.config import load_config, Config

@pytest.fixture
def mock_config_file(tmp_path):
    config_data = {
        "project_name": "test_project",
        "task": "classify",
        "data": {
            "raw_data_dir": "test_raw",
            "processed_data_dir": "test_processed",
            "roboflow": {
                "workspace": "test_workspace",
                "project": "test_project",
                "version": 1,
                "api_key": "test_key",
                "export_format": "yolov5"
            }
        },
        "model": {
            "model_type": "yolov8s.pt",
            "epochs": 1,
            "batch_size": 2,
            "img_size": 128,
            "device": "cpu"
        },
        "export": {
            "format": "onnx"
        },
        "api": {
            "host": "127.0.0.1",
            "port": 9000,
            "confidence_threshold": 0.5
        }
    }
    
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
        
    return str(config_file)

def test_load_config_success(mock_config_file):
    config = load_config(mock_config_file)
    assert isinstance(config, Config)
    assert config.project_name == "test_project"
    assert config.task == "classify"
    assert config.model.epochs == 1
    assert config.api.port == 9000
    assert config.data.roboflow.api_key == "test_key"

def test_load_config_not_found():
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent_config.yaml")
