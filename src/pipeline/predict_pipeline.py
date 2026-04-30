import os
import pickle
import json
import sys
import numpy as np

from src.utils.logger import get_logger
from src.utils.exception import CustomException

logger = get_logger(__name__)


class PredictPipeline:
    def __init__(self):
        self.model_path = "artifacts/final_model.pkl"
        self.vectorizer_path = "artifacts/data_transformation/vectorizer.pkl"
        self.data_path = "artifacts/data_transformation/processed_data.pkl"
        self.thresholds_path = "artifacts/thresholds.json"

        self.model = None
        self.vectorizer = None
        self.labels = None
        self.thresholds = None

        self._load_artifacts()

    def _load_artifacts(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model not found: {self.model_path}")

            if not os.path.exists(self.vectorizer_path):
                raise FileNotFoundError(f"Vectorizer not found: {self.vectorizer_path}")

            if not os.path.exists(self.data_path):
                raise FileNotFoundError(f"Processed data not found: {self.data_path}")

            # Load model
            with open(self.model_path, "rb") as f:
                obj = pickle.load(f)
                self.model = obj["model"] if isinstance(obj, dict) else obj

            # Load vectorizer
            with open(self.vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)

            # Load labels
            with open(self.data_path, "rb") as f:
                data = pickle.load(f)
                self.labels = data["labels"]

            # Load thresholds (optional)
            if os.path.exists(self.thresholds_path):
                with open(self.thresholds_path, "r") as f:
                    self.thresholds = json.load(f)

            logger.info("Artifacts loaded successfully")

        except Exception as e:
            logger.error("Artifact loading failed")
            raise CustomException(e, sys)

    def _predict_proba(self, X):
        try:
            if not hasattr(self.model, "predict_proba"):
                return None

            probs = self.model.predict_proba(X)

            # MultiOutputClassifier handling
            if isinstance(probs, list):
                probs = [p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in probs]
                probs = np.array(probs).T

            return probs

        except Exception as e:
            raise CustomException(e, sys)

    def _apply_thresholds(self, probs):
        preds = []

        for i in range(len(probs)):
            row = []
            for j, label in enumerate(self.labels):
                threshold = 0.5
                if self.thresholds:
                    threshold = self.thresholds.get(label, 0.5)

                row.append(int(probs[i][j] > threshold))
            preds.append(row)

        return preds

    def _format_output(self, preds, probs=None):
        results = []

        for i in range(len(preds)):
            pred_dict = dict(zip(self.labels, preds[i]))

            if probs is not None:
                prob_dict = dict(zip(self.labels, probs[i]))
                results.append({
                    "predictions": pred_dict,
                    "probabilities": prob_dict
                })
            else:
                results.append({
                    "predictions": pred_dict
                })

        return results

    def predict(self, text, return_proba=False):
        try:
            if not text or not isinstance(text, (str, list)):
                raise ValueError("Invalid input text")

            if isinstance(text, str):
                text = [text]

            X = self.vectorizer.transform(text)

            probs = self._predict_proba(X)

            if probs is not None:
                preds = self._apply_thresholds(probs)
            else:
                preds = self.model.predict(X)

            return self._format_output(preds, probs if return_proba else None)

        except Exception as e:
            raise CustomException(e, sys)