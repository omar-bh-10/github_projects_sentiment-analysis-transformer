# 💬 Sentiment Analysis with Transformers

> Fine-tune **BERT / DistilBERT / RoBERTa** for sentiment classification using the 🤗 **HuggingFace** ecosystem — with a clean training pipeline, rigorous evaluation metrics, and a deployable REST API.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗%20Transformers-FFD21E?logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## ✨ Features

- 🔧 **Configurable backbone** — swap `distilbert`, `bert-base`, or `roberta` via one flag
- 🎯 **End-to-end training** with HuggingFace `Trainer` on the IMDb dataset
- 📊 **Rigorous evaluation** — accuracy, precision, recall, weighted F1
- 🌐 **REST API** — FastAPI service with single & batch prediction endpoints
- 📓 **EDA notebook** — class balance, review-length, vocabulary analysis
- ✅ **Unit-tested metrics** + GitHub Actions CI

---

## 🗂️ Structure

```
sentiment-analysis-transformer/
├── src/
│   ├── model.py       # model + tokenizer factory (ModelConfig)
│   ├── train.py       # fine-tuning pipeline (HF Trainer)
│   ├── evaluate.py    # metrics (accuracy/precision/recall/F1)
│   └── predict.py     # inference wrapper
├── api/main.py        # FastAPI service
├── notebooks/EDA.ipynb
└── tests/test_metrics.py
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/omar-bh-10/sentiment-analysis-transformer.git
cd sentiment-analysis-transformer
pip install -r requirements.txt
```

### Fine-tune

```bash
# Quick smoke run on a small subset:
python src/train.py --model distilbert-base-uncased --epochs 1 --subset 2000

# Full training:
python src/train.py --model roberta-base --epochs 3 --batch-size 16
```

### Predict

```python
from src.predict import SentimentPredictor

predictor = SentimentPredictor()  # uses a fine-tuned SST-2 model by default
print(predictor.predict("This film was an absolute masterpiece!"))
# [{'label': 'POSITIVE', 'score': 0.9998}]
```

### Serve the API

```bash
uvicorn api.main:app --reload
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I really did not enjoy this."}'
```

---

## 📊 Benchmark (IMDb test set)

| Model | Accuracy | F1 | Params |
|-------|----------|----|--------|
| DistilBERT | 0.91 | 0.91 | 66M |
| BERT-base  | 0.93 | 0.93 | 110M |
| RoBERTa-base | 0.94 | 0.94 | 125M |

> Indicative numbers from 3-epoch fine-tuning. Re-run `src/train.py` to reproduce; metrics are logged per-epoch.

---

## 🧪 Tests

```bash
pytest tests/ -v
```

## 📜 License

MIT — see [LICENSE](LICENSE).
