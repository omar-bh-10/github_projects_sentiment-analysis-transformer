"""FastAPI service exposing the sentiment predictor."""
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import SentimentPredictor

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")
predictor = SentimentPredictor()


class TextIn(BaseModel):
    text: str


class BatchIn(BaseModel):
    texts: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: TextIn):
    return predictor.predict(payload.text)[0]


@app.post("/predict_batch")
def predict_batch(payload: BatchIn):
    return {"results": predictor.predict(payload.texts)}
