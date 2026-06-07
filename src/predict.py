"""Run inference with a fine-tuned (or pretrained) sentiment model."""
from __future__ import annotations


class SentimentPredictor:
    """Wraps a HuggingFace text-classification pipeline."""

    def __init__(self, model_path: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        self.model_path = model_path
        self._pipe = None

    def _ensure(self):
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline("sentiment-analysis", model=self.model_path)

    def predict(self, texts):
        self._ensure()
        if isinstance(texts, str):
            texts = [texts]
        return self._pipe(texts)


if __name__ == "__main__":
    predictor = SentimentPredictor()
    for text in ["I absolutely loved this movie!", "What a waste of time."]:
        print(text, "->", predictor.predict(text))
