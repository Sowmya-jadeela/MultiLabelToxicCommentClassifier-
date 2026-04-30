import os
import pickle
import numpy as np
from scipy.sparse import vstack

from src.utils.exception import CustomException


class DataBalancer:
    def __init__(self):
        self.input_dir = "artifacts/data_transformation"
        self.output_dir = "artifacts/data_balancing"

        os.makedirs(self.output_dir, exist_ok=True)

        self.X_path = os.path.join(self.input_dir, "X_train.pkl")
        self.y_path = os.path.join(self.input_dir, "y_train.pkl")

        self.X_bal_path = os.path.join(self.output_dir, "X_balanced.pkl")
        self.y_bal_path = os.path.join(self.output_dir, "y_balanced.pkl")

    def load_data(self):
        with open(self.X_path, "rb") as f:
            X = pickle.load(f)

        with open(self.y_path, "rb") as f:
            y = pickle.load(f)

        if hasattr(y, "values"):
            y = y.values

        return X, y

    def balance_data(self, X, y, target_multiplier=2):
        try:
            X_bal = X
            y_bal = y

            num_labels = y.shape[1]

            for i in range(num_labels):
                label_counts = np.bincount(y[:, i])

                if len(label_counts) < 2:
                    continue

                minority_class = np.argmin(label_counts)
                majority_class = np.argmax(label_counts)

                minority_idx = np.where(y[:, i] == minority_class)[0]
                majority_count = label_counts[majority_class]

                target_count = int(majority_count * target_multiplier)

                if len(minority_idx) == 0:
                    continue

                repeat_factor = target_count // len(minority_idx)
                remainder = target_count % len(minority_idx)

                resampled_idx = np.concatenate([
                    np.repeat(minority_idx, repeat_factor),
                    np.random.choice(minority_idx, remainder, replace=True)
                ])

                X_res = X[resampled_idx]
                y_res = y[resampled_idx]

                X_bal = vstack([X_bal, X_res])
                y_bal = np.vstack([y_bal, y_res])

            print("Balanced X shape:", X_bal.shape)
            print("Balanced y shape:", y_bal.shape)

            return X_bal, y_bal

        except Exception as e:
            raise CustomException(e)

    def save_data(self, X_bal, y_bal):
        with open(self.X_bal_path, "wb") as f:
            pickle.dump(X_bal, f)

        with open(self.y_bal_path, "wb") as f:
            pickle.dump(y_bal, f)

    def run(self):
        X, y = self.load_data()
        X_bal, y_bal = self.balance_data(X, y)
        self.save_data(X_bal, y_bal)


if __name__ == "__main__":
    balancer = DataBalancer()
    balancer.run()