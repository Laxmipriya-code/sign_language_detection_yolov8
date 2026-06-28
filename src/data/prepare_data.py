import os
import shutil
import random
from typing import Tuple, Optional
from roboflow import Roboflow
from ..utils.logger import setup_logger
from ..utils.config import Config

logger = setup_logger("data_preparation")

class DataPreparer:
    """Manages data preparation pipelines for classification and detection."""

    def __init__(self, config: Config):
        self.config = config

    def prepare(self, max_images_per_class: Optional[int] = None) -> str:
        """Main method to execute preparation depending on the task type.
        
        Args:
            max_images_per_class: Limit the number of images per class for classification.
                                  Useful for quick prototype training.
        """
        task = self.config.task.lower()
        if task == "classify":
            logger.info("Executing Image Classification data preparation pipeline...")
            return self.split_classification_dataset(max_images_per_class=max_images_per_class)
        elif task == "detect":
            logger.info("Executing Object Detection data preparation pipeline...")
            return self.download_roboflow_dataset()
        else:
            raise ValueError(f"Unsupported task type in configuration: {self.config.task}")

    def split_classification_dataset(
        self, 
        split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        max_images_per_class: Optional[int] = None
    ) -> str:
        """Splits raw image directory (Indian dataset) into train, val, and test splits.
        
        Args:
            split_ratio: A tuple of (train, val, test) split fractions. Must sum to 1.0.
            max_images_per_class: Maximum number of images to copy per class.
        """
        raw_dir = self.config.data.raw_data_dir
        processed_dir = self.config.data.processed_data_dir

        if not os.path.exists(raw_dir):
            raise FileNotFoundError(f"Raw data directory not found at: {raw_dir}")

        if sum(split_ratio) != 1.0:
            # Normalize split ratio if needed, or raise error
            s = sum(split_ratio)
            split_ratio = (split_ratio[0]/s, split_ratio[1]/s, split_ratio[2]/s)
            logger.warning(f"Split ratio does not sum to 1.0. Normalizing to: {split_ratio}")

        classes = sorted([d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))])
        logger.info(f"Found {len(classes)} classes in raw directory.")

        splits = ['train', 'val', 'test']
        
        # Check if already split
        if os.path.exists(processed_dir):
            # Check if folders contain files
            has_files = True
            for split in splits:
                split_path = os.path.join(processed_dir, split)
                if not os.path.exists(split_path) or not os.listdir(split_path):
                    has_files = False
                    break
            if has_files:
                logger.info(f"Processed dataset already exists at {processed_dir}. Skipping split.")
                return processed_dir

        # Initialize directories
        for split in splits:
            for c in classes:
                os.makedirs(os.path.join(processed_dir, split, c), exist_ok=True)

        logger.info(f"Splitting raw dataset into train/val/test splits in: {processed_dir}")

        # Set random seed for reproducible splits
        random.seed(42)

        for c in classes:
            class_dir = os.path.join(raw_dir, c)
            images = [img for img in os.listdir(class_dir) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
            random.shuffle(images)

            if max_images_per_class is not None:
                images = images[:max_images_per_class]

            num_images = len(images)
            train_idx = int(num_images * split_ratio[0])
            val_idx = train_idx + int(num_images * split_ratio[1])

            train_imgs = images[:train_idx]
            val_imgs = images[train_idx:val_idx]
            test_imgs = images[val_idx:]

            # Copy files
            for img_name in train_imgs:
                shutil.copy2(os.path.join(class_dir, img_name), os.path.join(processed_dir, 'train', c, img_name))
            for img_name in val_imgs:
                shutil.copy2(os.path.join(class_dir, img_name), os.path.join(processed_dir, 'val', c, img_name))
            for img_name in test_imgs:
                shutil.copy2(os.path.join(class_dir, img_name), os.path.join(processed_dir, 'test', c, img_name))

            logger.info(f"Class '{c}': train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

        logger.info("Data splitting completed successfully.")
        return processed_dir

    def download_roboflow_dataset(self) -> str:
        """Downloads ASL detection dataset from Roboflow using credentials in config."""
        rf_cfg = self.config.data.roboflow
        logger.info(f"Connecting to Roboflow workspace '{rf_cfg.workspace}'...")
        
        try:
            rf = Roboflow(api_key=rf_cfg.api_key)
            project = rf.workspace(rf_cfg.workspace).project(rf_cfg.project)
            logger.info(f"Downloading version {rf_cfg.version} formatted for {rf_cfg.export_format}...")
            
            # Download will default to download directory inside the workspace
            dataset = project.version(rf_cfg.version).download(rf_cfg.export_format)
            logger.info(f"Roboflow dataset downloaded successfully to: {dataset.location}")
            return dataset.location
        except Exception as e:
            logger.error(f"Failed to download dataset from Roboflow: {str(e)}")
            raise e
