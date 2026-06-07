"""Model & tokenizer factory for transformer-based sentiment analysis."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    model_name: str = "distilbert-base-uncased"
    num_labels: int = 2
    max_length: int = 256
    id2label: dict | None = None

    def __post_init__(self) -> None:
        if self.id2label is None:
            self.id2label = {0: "NEGATIVE", 1: "POSITIVE"}


def load_model_and_tokenizer(config: ModelConfig):
    """Load a HuggingFace sequence-classification model + tokenizer.

    Imports are lazy so the rest of the package (and unit tests) don't require
    torch/transformers to be installed.
    """
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

    label2id = {v: k for k, v in config.id2label.items()}
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=label2id,
    )
    return model, tokenizer
