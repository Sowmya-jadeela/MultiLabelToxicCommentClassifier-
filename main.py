import argparse

from src.pipeline.train_pipeline import TrainPipeline
from src.pipeline.predict_pipeline import PredictPipeline
from src.utils.explainability.lime_explainer import LimeExplainerWrapper  # ✅ correct path


def run_train():
    pipeline = TrainPipeline()
    pipeline.run_pipeline()


def run_predict(text):
    pipeline = PredictPipeline()
    result = pipeline.predict(text)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--text", type=str, default="")
    args = parser.parse_args()

    if args.mode == "train":
        run_train()
    elif args.mode == "predict":
        run_predict(args.text)