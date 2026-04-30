import os
import pickle
import time

from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(self):
        self.data_path = "artifacts/data_transformation/processed_data.pkl"
        self.model_dir = "artifacts/model_trainer"

        os.makedirs(self.model_dir, exist_ok=True)

        self.best_model_path = os.path.join(self.model_dir, "best_model.pkl")

    def load_data(self):
        with open(self.data_path, "rb") as f:
            data = pickle.load(f)

        X = data["X_train"]
        y = data["y_train"]

        logger.info(f"X shape: {X.shape}")
        logger.info(f"y shape: {y.shape}")

        return X, y

    def run(self):
        try:
            logger.info("Starting model training")

            X, y = self.load_data()

            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            models = {
                "SGD": SGDClassifier(
                    loss="log_loss",
                    max_iter=2000,
                    alpha=1e-4,
                    penalty="l2",
                    class_weight="balanced"
                ),

                "LogisticRegression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear"
                ),

                "LinearSVC": CalibratedClassifierCV(
                    estimator=LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=3000
                    ),
                    method="sigmoid",
                    cv=3
                )
            }

            best_score = 0
            best_model = None
            best_name = None

            for name, base_model in models.items():
                logger.info(f"Training {name}")

                model = MultiOutputClassifier(base_model)

                start = time.time()

                model.fit(X_train, y_train)

                y_pred = model.predict(X_val)
                f1 = f1_score(y_val, y_pred, average="micro")

                duration = time.time() - start

                logger.info(f"{name} F1 Score: {f1:.4f}")
                logger.info(f"{name} Training Time: {duration:.2f}s")

                if f1 > best_score:
                    best_score = f1
                    best_model = model
                    best_name = name

            logger.info(f"Best Model: {best_name}")
            logger.info(f"Best F1 Score: {best_score:.4f}")

            with open(self.best_model_path, "wb") as f:
                pickle.dump(best_model, f)

            logger.info(f"Model saved at {self.best_model_path}")

        except Exception as e:
            logger.error("Training failed")
            raise CustomException(e)


if __name__ == "__main__":
    ModelTrainer().run()