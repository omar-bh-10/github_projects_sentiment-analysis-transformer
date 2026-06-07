"""Fine-tune a transformer for sentiment analysis on the IMDb dataset.

Usage:
    python src/train.py --model distilbert-base-uncased --epochs 3 --batch-size 16
"""
from __future__ import annotations

import argparse

from model import ModelConfig, load_model_and_tokenizer
from evaluate import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--subset", type=int, default=0,
                        help="if >0, use only N train examples (quick experiments)")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import (DataCollatorWithPadding, Trainer, TrainingArguments)

    config = ModelConfig(model_name=args.model, max_length=args.max_length)
    model, tokenizer = load_model_and_tokenizer(config)

    dataset = load_dataset("imdb")
    if args.subset > 0:
        dataset["train"] = dataset["train"].shuffle(seed=42).select(range(args.subset))
        dataset["test"] = dataset["test"].shuffle(seed=42).select(range(args.subset // 2))

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = dataset.map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print("Final evaluation:", trainer.evaluate())
    trainer.save_model(f"{args.output_dir}/best")
    tokenizer.save_pretrained(f"{args.output_dir}/best")


if __name__ == "__main__":
    main()
