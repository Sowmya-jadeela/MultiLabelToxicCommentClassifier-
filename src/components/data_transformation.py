import os
import sys
import pickle
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.logger import get_logger
from src.utils.exception import CustomException

logger = get_logger(__name__)


class DataTransformation:
    def __init__(self):
        self.ingestion_dir = "artifacts/data_ingestion"
        self.transformation_dir = "artifacts/data_transformation"

        os.makedirs(self.transformation_dir, exist_ok=True)

        self.train_path = os.path.join(self.ingestion_dir, "train.csv")
        self.test_path = os.path.join(self.ingestion_dir, "test.csv")

        self.vectorizer_path = os.path.join(self.transformation_dir, "vectorizer.pkl")
        self.data_path = os.path.join(self.transformation_dir, "processed_data.pkl")

    def clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def run(self):
        try:
            logger.info("Starting data transformation")

            train_df = pd.read_csv(self.train_path)
            test_df = pd.read_csv(self.test_path)

            # Balanced approach: speed + decent performance
            train_df = train_df.sample(30000, random_state=42)

            train_df["comment_text"] = train_df["comment_text"].fillna("").apply(self.clean_text)
            test_df["comment_text"] = test_df["comment_text"].fillna("").apply(self.clean_text)

            label_cols = [
                "toxic",
                "severe_toxic",
                "obscene",
                "threat",
                "insult",
                "identity_hate"
            ]

            # 🔥 IMPROVED FEATURES (MAIN UPGRADE)
            vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),   # BIG improvement
                min_df=3,
                max_df=0.9,
                stop_words="english",
                sublinear_tf=True     # improves performance slightly
            )

            logger.info("Fitting TF-IDF vectorizer")

            X_train = vectorizer.fit_transform(train_df["comment_text"])
            X_test = vectorizer.transform(test_df["comment_text"])

            data_bundle = {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": train_df[label_cols].values,
                "y_test": test_df[label_cols].values,
                "labels": label_cols
            }

            with open(self.vectorizer_path, "wb") as f:
                pickle.dump(vectorizer, f)

            with open(self.data_path, "wb") as f:
                pickle.dump(data_bundle, f)

            logger.info("Data transformation completed successfully")

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    DataTransformation().run()