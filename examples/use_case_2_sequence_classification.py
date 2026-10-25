#!/usr/bin/env python3
"""
Use Case 2: DNA Sequence Classification

This script fine-tunes DNABERT-2 for DNA sequence classification tasks.
Supports binary and multi-class classification with LoRA for efficient fine-tuning.

Usage:
    python use_case_2_sequence_classification.py --data_path examples/data --epochs 3
    python use_case_2_sequence_classification.py --data_path examples/data --use_lora --output_dir results/
"""

import argparse
import os
import csv
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from transformers.models.bert.configuration_bert import BertConfig
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model, TaskType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from classify_dna_sequences import (
    DEFAULT_CONFIG as CLASSIFIER_DEFAULT_CONFIG,
    encode_class_labels,
    save_classification_artifact,
    set_global_seed,
)
from lib.model_security import resolve_model_reference

class DNADataset(Dataset):
    """Dataset class for DNA sequences and labels."""

    def __init__(self, sequences, labels, tokenizer, max_length=512):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = str(self.sequences[idx])
        label = int(self.labels[idx])

        # Tokenize sequence
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_data(data_path):
    """Load training, validation, and test data."""
    train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
    dev_df = pd.read_csv(os.path.join(data_path, 'dev.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))

    return train_df, dev_df, test_df

def load_model_and_tokenizer(num_labels=2, use_lora=False):
    """Load DNABERT-2 model for classification."""
    model_name = resolve_model_reference(None)

    try:
        # Try newer transformers version
        config = BertConfig.from_pretrained(model_name)
        config.num_labels = num_labels
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=True, config=config
        )
    except:
        # Fall back to older version
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=True, num_labels=num_labels
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if use_lora:
        # Apply LoRA for efficient fine-tuning
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["Wqkv", "dense"]
        )
        model = get_peft_model(model, lora_config)
        print("LoRA applied to model")

    return model, tokenizer

def compute_metrics(eval_pred):
    """Compute metrics for evaluation."""
    predictions, labels = eval_pred
    # Handle tuple predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    # Handle different prediction shapes
    if len(predictions.shape) > 2:
        predictions = predictions.reshape(-1, predictions.shape[-1])
    predictions = np.argmax(predictions, axis=-1)

    accuracy = accuracy_score(labels, predictions)
    return {"accuracy": accuracy}

def train_model(
    train_dataset,
    eval_dataset,
    model,
    tokenizer,
    output_dir,
    epochs=3,
    seed=42,
    learning_rate=2e-5,
):
    """Train the classification model."""

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),  # Use fp16 if CUDA available
        seed=seed,
        learning_rate=learning_rate,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train model
    print("Starting training...")
    trainer.train()

    return trainer

def evaluate_model(trainer, test_dataset):
    """Evaluate model on test dataset."""
    print("Evaluating on test dataset...")
    results = trainer.evaluate(test_dataset)
    print(f"Test Accuracy: {results['eval_accuracy']:.4f}")

    # Get predictions for detailed analysis
    predictions = trainer.predict(test_dataset)
    pred_logits = predictions.predictions
    if isinstance(pred_logits, tuple):
        pred_logits = pred_logits[0]
    if len(pred_logits.shape) > 2:
        pred_logits = pred_logits.reshape(-1, pred_logits.shape[-1])
    y_pred = np.argmax(pred_logits, axis=-1)
    y_true = predictions.label_ids

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    return results


def save_model_artifact(
    model,
    tokenizer,
    output_dir,
    label_map,
    args,
    dataset_sizes,
    metrics,
):
    """Persist the exact artifact contract consumed by the prediction tool."""
    artifact_config = dict(CLASSIFIER_DEFAULT_CONFIG)
    artifact_config.update(
        {
            "use_lora": bool(args.use_lora),
            "epochs": args.epochs,
            "max_length": args.max_length,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
        }
    )
    artifact_metrics = dict(metrics)
    if "test_accuracy" not in artifact_metrics and "eval_accuracy" in metrics:
        artifact_metrics["test_accuracy"] = metrics["eval_accuracy"]
    return save_classification_artifact(
        model=model,
        tokenizer=tokenizer,
        output_dir=Path(output_dir),
        label_map=label_map,
        config=artifact_config,
        dataset_sizes=dataset_sizes,
        metrics=artifact_metrics,
        input_dir=Path(args.data_path),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tune DNABERT-2 for sequence classification")
    parser.add_argument('--data_path', type=str, default='examples/data',
                        help='Path to directory containing train.csv, dev.csv, test.csv')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--max_length', type=int, default=100, help='Maximum sequence length')
    parser.add_argument('--use_lora', action='store_true', help='Use LoRA for efficient fine-tuning')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save model and results')

    args = parser.parse_args(argv)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading data...")
    train_df, dev_df, test_df = load_data(args.data_path)
    encoded_frames, label_map = encode_class_labels(
        {
            "train": train_df,
            "dev": dev_df,
            "test": test_df,
        }
    )
    train_df = encoded_frames["train"]
    dev_df = encoded_frames["dev"]
    test_df = encoded_frames["test"]

    # Determine number of unique labels
    num_labels = len(label_map)
    print(f"Found {num_labels} unique labels")

    print("Loading model and tokenizer...")
    set_global_seed(args.seed)
    model, tokenizer = load_model_and_tokenizer(num_labels=num_labels, use_lora=args.use_lora)

    print("Creating datasets...")
    train_dataset = DNADataset(
        train_df['sequence'].tolist(),
        train_df['label'].tolist(),
        tokenizer,
        max_length=args.max_length
    )

    eval_dataset = DNADataset(
        dev_df['sequence'].tolist(),
        dev_df['label'].tolist(),
        tokenizer,
        max_length=args.max_length
    )

    test_dataset = DNADataset(
        test_df['sequence'].tolist(),
        test_df['label'].tolist(),
        tokenizer,
        max_length=args.max_length
    )

    print(f"Dataset sizes: Train={len(train_dataset)}, Dev={len(eval_dataset)}, Test={len(test_dataset)}")

    # Train model
    trainer = train_model(
        train_dataset, eval_dataset, model, tokenizer,
        args.output_dir,
        epochs=args.epochs,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )

    # Evaluate on test set
    test_results = evaluate_model(trainer, test_dataset)
    artifact_manifest = save_model_artifact(
        model=trainer.model,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        label_map=label_map,
        args=args,
        dataset_sizes={
            "train": len(train_dataset),
            "dev": len(eval_dataset),
            "test": len(test_dataset),
        },
        metrics=test_results,
    )

    # Save results
    results_file = os.path.join(args.output_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Test Accuracy: {test_results['eval_accuracy']:.4f}\n")
        f.write(f"Arguments: {args}\n")
        f.write(f"Artifact: {artifact_manifest['artifact_dir']}\n")

    print(f"Training completed! Results saved to {args.output_dir}")
    print(f"Model artifact saved to {artifact_manifest['artifact_dir']}")
    return artifact_manifest

if __name__ == "__main__":
    main()
