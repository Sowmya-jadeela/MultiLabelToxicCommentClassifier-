# =========================
# TARGET LABELS
# =========================
TARGET_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]


# =========================
# TEXT COLUMN
# =========================
TEXT_COLUMN = "comment_text"


# =========================
# FILE PATHS
# =========================
TRAIN_DATA_PATH = "data/raw/train.csv"
PROCESSED_DATA_PATH = "data/processed/processed.csv"


# =========================
# ARTIFACT PATHS
# =========================
ARTIFACT_DIR = "artifacts"

MODEL_PATH = "artifacts/final_model.pkl"
VECTORIZER_PATH = "artifacts/data_transformation/vectorizer.pkl"


# =========================
# MODEL SETTINGS
# =========================
TEST_SIZE = 0.2
RANDOM_STATE = 42


# =========================
# TF-IDF SETTINGS
# =========================
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)