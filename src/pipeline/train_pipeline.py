import os
import shutil

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_training import ModelTrainer
from src.components.model_evaluation import ModelEvaluation

from src.utils.logger import get_logger
from src.utils.exception import CustomException

logger = get_logger(__name__)


class TrainPipeline:
    def __init__(self):
        self.model_dir = "artifacts/model_trainer"
        self.best_model_path = os.path.join(self.model_dir, "best_model.pkl")
        self.final_model_path = "artifacts/final_model.pkl"

    def save_final_model(self):
        if not os.path.exists(self.best_model_path):
            raise FileNotFoundError(f"{self.best_model_path} not found")

        shutil.copy(self.best_model_path, self.final_model_path)
        logger.info(f"Final model saved at: {self.final_model_path}")

    def run_pipeline(self):
        try:
            logger.info("===== TRAIN PIPELINE START =====")

            # Step 1: Data Ingestion
            DataIngestion().run()

            # Step 2: Data Transformation
            DataTransformation().run()

            # Step 3: Model Training
            ModelTrainer().run()

            # Step 4: Model Evaluation
            results = ModelEvaluation().run()

            if isinstance(results, dict):
                logger.info("Evaluation Summary:")
                for key, value in results.items():
                    logger.info(f"{key}: {value:.4f}")

            # Step 5: Save Final Model
            self.save_final_model()

            logger.info("===== TRAIN PIPELINE END =====")

        except Exception as e:
            logger.error("Train pipeline failed")
            raise CustomException(e)


if __name__ == "__main__":
    TrainPipeline().run_pipeline()