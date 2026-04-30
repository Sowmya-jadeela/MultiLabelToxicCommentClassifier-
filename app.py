import time
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline.predict_pipeline import PredictPipeline
from src.constants import TARGET_COLUMNS
from src.utils.explainability.lime_explainer import LimeExplainerWrapper
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Toxic Comment Classifier API",
    version="2.2.0"
)

start_time = time.time()


# =========================
# STARTUP
# =========================
@app.on_event("startup")
def load_model():
    try:
        pipeline = PredictPipeline()

        # FIX: pass dependencies correctly
        explainer = LimeExplainerWrapper(
            model=pipeline.model,
            vectorizer=pipeline.vectorizer,
            labels=pipeline.labels
        )

        app.state.pipeline = pipeline
        app.state.explainer = explainer
        app.state.init_error = None

        logger.info("Pipeline and explainer loaded successfully")

    except Exception as e:
        app.state.pipeline = None
        app.state.explainer = None
        app.state.init_error = str(e)

        logger.error(f"Startup failed: {e}")


# =========================
# REQUEST / RESPONSE MODELS
# =========================
class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    return_proba: Optional[bool] = False


class PredictionResponse(BaseModel):
    predictions: Dict[str, int]
    probabilities: Optional[Dict[str, float]] = None
    confidence: Optional[Dict[str, str]] = None
    processing_time_ms: float


# =========================
# HELPERS
# =========================
def get_confidence(score: float) -> str:
    if score >= 0.8:
        return "high"
    elif score >= 0.5:
        return "medium"
    return "low"


# =========================
# HEALTH CHECK
# =========================
@app.get("/")
def health():
    return {
        "status": "running",
        "model_loaded": app.state.pipeline is not None,
        "uptime_seconds": round(time.time() - start_time, 2),
        "error": app.state.init_error
    }


# =========================
# PREDICT
# =========================
@app.post("/predict", response_model=PredictionResponse)
def predict(request: TextRequest):
    pipeline = app.state.pipeline

    if pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        start = time.time()

        result = pipeline.predict(
            request.text,
            return_proba=request.return_proba
        )

        # FIX: safe handling
        if not result or not isinstance(result, list):
            raise ValueError("Invalid prediction output")

        output = result[0]

        predictions = output.get("predictions", {})

        # Ensure all labels exist
        for label in TARGET_COLUMNS:
            predictions.setdefault(label, 0)

        probabilities = output.get("probabilities")
        confidence = None

        if request.return_proba and probabilities is not None:
            confidence = {
                label: get_confidence(probabilities.get(label, 0.0))
                for label in TARGET_COLUMNS
            }

        latency = round((time.time() - start) * 1000, 2)

        return PredictionResponse(
            predictions=predictions,
            probabilities=probabilities if request.return_proba else None,
            confidence=confidence if request.return_proba else None,
            processing_time_ms=latency
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# EXPLAIN
# =========================
@app.post("/explain")
def explain(request: TextRequest):
    pipeline = app.state.pipeline
    explainer = app.state.explainer

    if pipeline is None or explainer is None:
        raise HTTPException(status_code=500, detail="Model or explainer not loaded")

    try:
        result = pipeline.predict(request.text)

        if not result or not isinstance(result, list):
            raise ValueError("Invalid prediction output")

        output = result[0]

        predictions = output.get("predictions", {})

        # Ensure all labels exist
        for label in TARGET_COLUMNS:
            predictions.setdefault(label, 0)

        explanation = explainer.explain(request.text)

        return {
            "predictions": predictions,
            "explanations": explanation
        }

    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))