from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HousingFeatures, PredictionResponse

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run src/train.py first.")
    app.state.model = joblib.load(MODEL_PATH)
    yield
    app.state.model = None


app = FastAPI(title="Housing Price Prediction API", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HousingFeatures):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    row = pd.DataFrame([features.model_dump()])
    pred = float(model.predict(row)[0])

    return PredictionResponse(
        predicted_value_100k=round(pred, 4),
        predicted_value_usd=round(pred * 100_000, 2),
    )