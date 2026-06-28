import os
import shutil
import pytest
from src.utils.config import Config
from src.data.prepare_data import DataPreparer

@pytest.fixture
def temp_dataset_env(tmp_path):
    # Create raw folders
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    
    classes = ["A", "B"]
    for c in classes:
        class_dir = raw_dir / c
        class_dir.mkdir(parents=True)
        # Create some dummy image files
        for i in range(10):
            dummy_file = class_dir / f"{i}.jpg"
            dummy_file.write_text("dummy content")
            
    # Mock config object
    class MockConfig:
        task = "classify"
        class MockData:
            raw_data_dir = str(raw_dir)
            processed_data_dir = str(processed_dir)
            roboflow = None
        data = MockData()
        
    return MockConfig(), raw_dir, processed_dir, classes

def test_split_classification_dataset(temp_dataset_env):
    config, raw_dir, processed_dir, classes = temp_dataset_env
    preparer = DataPreparer(config)
    
    # Run splitting with 80-10-10 ratio
    output_dir = preparer.split_classification_dataset(split_ratio=(0.8, 0.1, 0.1))
    
    assert output_dir == str(processed_dir)
    assert os.path.exists(processed_dir)
    
    for split in ["train", "val", "test"]:
        split_path = os.path.join(processed_dir, split)
        assert os.path.exists(split_path)
        for c in classes:
            class_split_path = os.path.join(split_path, c)
            assert os.path.exists(class_split_path)
            
    # Verify counts: total 10 files per class
    # train should have 8, val 1, test 1 (due to int truncation logic)
    train_a_files = os.listdir(os.path.join(processed_dir, "train", "A"))
    val_a_files = os.listdir(os.path.join(processed_dir, "val", "A"))
    test_a_files = os.listdir(os.path.join(processed_dir, "test", "A"))
    
    assert len(train_a_files) == 8
    assert len(val_a_files) == 1
    assert len(test_a_files) == 1
