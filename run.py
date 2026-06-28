import os
import argparse
import uvicorn
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.data.prepare_data import DataPreparer
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator
from src.models.export import ModelExporter

logger = setup_logger("runner")

def main():
    parser = argparse.ArgumentParser(description="Sign Language Detection ML Pipeline Runner")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["prepare-data", "train", "evaluate", "export", "serve"],
        help="Pipeline phase to run."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override training epochs."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Override model path for evaluate/export/serve."
    )
    parser.add_argument(
        "--max-images-per-class",
        type=int,
        help="Limit images per class during classification data split (for quick prototype testing)."
    )

    args = parser.parse_args()

    # Load configuration
    try:
        config = load_config(args.config)
        logger.info(f"Loaded config: {args.config}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {str(e)}")
        return

    if args.mode == "prepare-data":
        logger.info("Executing phase: Data Preparation")
        preparer = DataPreparer(config)
        try:
            output_path = preparer.prepare(max_images_per_class=args.max_images_per_class if hasattr(args, 'max_images_per_class') else None)
            logger.info(f"Data preparation completed. Output located at: {output_path}")
        except Exception as e:
            logger.error(f"Data preparation failed: {str(e)}")

    elif args.mode == "train":
        logger.info("Executing phase: Model Training")
        
        # Override config epochs if passed in CLI
        if args.epochs:
            config.model.epochs = args.epochs
            
        task = config.task.lower()
        
        # Determine dataset path
        if task == "classify":
            data_path = config.data.processed_data_dir
            # Ensure dataset has been prepared
            if not os.path.exists(data_path) or not os.listdir(data_path):
                logger.info(f"Dataset path {data_path} is empty. Running preparation first...")
                preparer = DataPreparer(config)
                preparer.prepare()
        else: # detect
            # Roboflow downloads the dataset to datasets/american-sign-language-letters-X/
            # Look for directories matching this pattern
            import glob
            downloaded = glob.glob("american-sign-language-letters*")
            if downloaded:
                data_path = os.path.join(downloaded[0], "data.yaml")
            else:
                logger.info("ASL detection dataset not found. Running Roboflow download first...")
                preparer = DataPreparer(config)
                dataset_loc = preparer.prepare()
                data_path = os.path.join(dataset_loc, "data.yaml")

        trainer = ModelTrainer(config)
        try:
            weights_path = trainer.train(data_path)
            logger.info(f"Training successfully completed. Best weights: {weights_path}")
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")

    elif args.mode == "evaluate":
        logger.info("Executing phase: Model Evaluation")
        
        # Resolve weights path
        weights = args.model_path
        task = config.task.lower()
        if not weights:
            candidates = [
                os.path.join("runs", "classify" if task == "classify" else "detect", config.project_name, f"{task}_train", "weights", "best.pt"),
                os.path.join(config.project_name, f"{task}_train", "weights", "best.pt"),
                os.path.join("runs", f"{task}_train", "weights", "best.pt"),
            ]
            for path in candidates:
                if os.path.exists(path):
                    weights = path
                    break
            if not weights:
                weights = candidates[0]  # default fallback
            
        if not os.path.exists(weights):
            logger.error(f"Model weights file not found at: {weights}. Please specify --model-path or run training first.")
            return
            
        if task == "classify":
            data_path = config.data.processed_data_dir
        else:
            import glob
            downloaded = glob.glob("american-sign-language-letters*")
            data_path = os.path.join(downloaded[0], "data.yaml") if downloaded else ""
            
        if not os.path.exists(data_path):
            logger.error(f"Dataset path {data_path} not found. Please prepare data first.")
            return

        evaluator = ModelEvaluator(config)
        try:
            metrics = evaluator.evaluate(weights, data_path)
            logger.info(f"Evaluation finished. Metrics: {metrics}")
        except Exception as e:
            logger.error(f"Model evaluation failed: {str(e)}")

    elif args.mode == "export":
        logger.info("Executing phase: Model Export")
        
        weights = args.model_path
        task = config.task.lower()
        if not weights:
            candidates = [
                os.path.join("runs", "classify" if task == "classify" else "detect", config.project_name, f"{task}_train", "weights", "best.pt"),
                os.path.join(config.project_name, f"{task}_train", "weights", "best.pt"),
                os.path.join("runs", f"{task}_train", "weights", "best.pt"),
            ]
            for path in candidates:
                if os.path.exists(path):
                    weights = path
                    break
            if not weights:
                weights = candidates[0]  # default fallback
            
        if not os.path.exists(weights):
            logger.error(f"Weights file not found: {weights}. Train model first or specify --model-path.")
            return

        exporter = ModelExporter(config)
        try:
            exported_path = exporter.export(weights, format_type=config.export.format)
            logger.info(f"Model exported successfully. Path: {exported_path}")
        except Exception as e:
            logger.error(f"Model export failed: {str(e)}")

    elif args.mode == "serve":
        logger.info("Executing phase: Serve (FastAPI)")
        host = config.api.host
        port = config.api.port
        logger.info(f"Starting API server on http://{host}:{port}...")
        uvicorn.run("src.api.app:app", host=host, port=port, reload=True)

if __name__ == "__main__":
    main()
