import os
import pickle
import sys
import json
import numpy as np

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    accuracy_score,
    classification_report
)

from src.utils.logger import get_logger
from src.utils.exception import CustomException

logger = get_logger(__name__)


class ModelEvaluation:
    def __init__(self):
        self.data_path = "artifacts/data_transformation/processed_data.pkl"
        self.model_path = "artifacts/model_trainer/best_model.pkl"
        self.threshold_path = "artifacts/thresholds.json"

    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"{self.data_path} not found")

        with open(self.data_path, "rb") as f:
            data = pickle.load(f)

        return data["X_test"], data["y_test"], data["labels"]

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"{self.model_path} not found")

        with open(self.model_path, "rb") as f:
            model = pickle.load(f)

        if not hasattr(model, "predict"):
            raise TypeError("Loaded object is not a valid model")

        return model

    def find_optimal_thresholds(self, model, X_test, y_test, labels):
        thresholds = {}

        if not hasattr(model, "predict_proba"):
            logger.warning("Model does not support probability predictions")
            return thresholds

        probs = model.predict_proba(X_test)

        # Handle MultiOutputClassifier output
        if isinstance(probs, list):
            probs = [p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in probs]
            probs = np.array(probs).T

        for i, label in enumerate(labels):
            best_thresh = 0.5
            best_f1 = 0

            for t in np.arange(0.1, 0.9, 0.05):
                preds = (probs[:, i] > t).astype(int)
                score = f1_score(y_test[:, i], preds)

                if score > best_f1:
                    best_f1 = score
                    best_thresh = t

            thresholds[label] = round(best_thresh, 2)

        return thresholds

    def evaluate(self, y_test, y_pred, labels):
        results = {}

        results["f1_micro"] = f1_score(y_test, y_pred, average="micro")
        results["f1_macro"] = f1_score(y_test, y_pred, average="macro")
        results["f1_weighted"] = f1_score(y_test, y_pred, average="weighted")

        results["precision_micro"] = precision_score(y_test, y_pred, average="micro", zero_division=0)
        results["recall_micro"] = recall_score(y_test, y_pred, average="micro", zero_division=0)

        results["precision_macro"] = precision_score(y_test, y_pred, average="macro", zero_division=0)
        results["recall_macro"] = recall_score(y_test, y_pred, average="macro", zero_division=0)

        results["hamming_loss"] = hamming_loss(y_test, y_pred)
        results["subset_accuracy"] = accuracy_score(y_test, y_pred)

        print("\n===== Overall Metrics =====")
        for k, v in results.items():
            print(f"{k}: {v:.4f}")

        print("\n===== Per-label Metrics =====")

        for i, label in enumerate(labels):
            f1 = f1_score(y_test[:, i], y_pred[:, i], zero_division=0)
            precision = precision_score(y_test[:, i], y_pred[:, i], zero_division=0)
            recall = recall_score(y_test[:, i], y_pred[:, i], zero_division=0)

            print(f"{label}: F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")

        print("\n===== Classification Report =====")
        print(classification_report(y_test, y_pred, target_names=labels, zero_division=0))

        return results

    def run(self):
        try:
            logger.info("Starting model evaluation")

            X_test, y_test, labels = self.load_data()
            model = self.load_model()

            # Default predictions
            y_pred = model.predict(X_test)

            # Evaluate baseline
            results = self.evaluate(y_test, y_pred, labels)

            # Threshold tuning
            thresholds = self.find_optimal_thresholds(model, X_test, y_test, labels)

            if thresholds:
                print("\n===== Optimal Thresholds =====")
                for k, v in thresholds.items():
                    print(f"{k}: {v}")

                # Save thresholds
                with open(self.threshold_path, "w") as f:
                    json.dump(thresholds, f)

                logger.info(f"Thresholds saved at {self.threshold_path}")

            return results

        except Exception as e:
            logger.error("Evaluation failed")
            raise CustomException(e, sys)


if __name__ == "__main__":
    ModelEvaluation().run()