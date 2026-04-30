import os
import sys
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger
from src.utils.exception import CustomException

logger = get_logger(__name__)


# =========================
# CONFIG LOADER
# =========================
def load_config():
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base_dir, "config", "config.yaml")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")

        with open(config_path, "r") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Config file is empty or invalid YAML")

        return config

    except Exception as e:
        raise CustomException(e, sys)


# =========================
# DATA INGESTION CLASS
# =========================
class DataIngestion:
    def __init__(self):
        try:
            config = load_config()

            self.raw_data_path = config["data"]["raw_path"]
            self.artifact_dir = config["data"]["artifact_dir"]

            self.test_size = config["split"]["test_size"]
            self.random_state = config["split"]["random_state"]

            self.train_path = os.path.join(self.artifact_dir, "train.csv")
            self.test_path = os.path.join(self.artifact_dir, "test.csv")

        except Exception as e:
            raise CustomException(e, sys)

    def _validate(self, df: pd.DataFrame):
        if "comment_text" not in df.columns:
            raise ValueError("Missing required column: comment_text")

    def run(self):
        try:
            logger.info("Starting data ingestion")

            # Check file
            if not os.path.exists(self.raw_data_path):
                raise FileNotFoundError(f"{self.raw_data_path} not found")

            # Load
            df = pd.read_csv(self.raw_data_path)
            logger.info(f"Data loaded with shape: {df.shape}")

            # Validate
            self._validate(df)

            # Clean
            df["comment_text"] = df["comment_text"].fillna("")

            # Split
            train_df, test_df = train_test_split(
                df,
                test_size=self.test_size,
                random_state=self.random_state
            )

            logger.info(f"Train shape: {train_df.shape}")
            logger.info(f"Test shape: {test_df.shape}")

            # Create directory
            os.makedirs(self.artifact_dir, exist_ok=True)

            # Save
            train_df.to_csv(self.train_path, index=False)
            test_df.to_csv(self.test_path, index=False)

            logger.info(f"Train saved at: {self.train_path}")
            logger.info(f"Test saved at: {self.test_path}")

            return self.train_path, self.test_path

        except Exception as e:
            logger.error("Data ingestion failed")
            raise CustomException(e, sys)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    try:
        ingestion = DataIngestion()
        train_path, test_path = ingestion.run()

        print("Train:", train_path)
        print("Test:", test_path)

    except Exception as e:
        print(e)