#!/usr/bin/env python3
"""
Script: classify_dna_sequences.py
Description: Fine-tune DNABERT-2 for DNA sequence classification

Original Use Case: examples/use_case_2_sequence_classification.py
Dependencies Removed: None (self-contained with LoRA support)

Usage:
    python scripts/classify_dna_sequences.py --input <data_dir> --output <output_dir>

Example:
    python scripts/classify_dna_sequences.py --input examples/data \
        --output "$DNABERT2_MODEL_ROOTS/classification" --epochs 3 --seed 42 --use_lora
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json

# Essential scientific packages
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from transformers.models.bert.configuration_bert import BertConfig
from torch.utils.data import Dataset
from lib.config import load_config_file, merge_config, validate_config
from lib.io import load_sequence_records
from lib.model_security import resolve_model_reference

# Optional PEFT for LoRA
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "zhihan1996/DNABERT-2-117M",
    "max_length": 100,
    "epochs": 3,
    "batch_size_train": 8,
    "batch_size_eval": 16,
    "learning_rate": 2e-5,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "device": "auto",
    "trust_remote_code": True,
    "use_lora": False,
    "validate_sequences": True,
    "seed": 42,
    "lora": {
        "r": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["Wqkv", "dense"]
    }
}

# ==============================================================================
# Dataset Class (inlined from use case)
# ==============================================================================
class DNADataset(Dataset):
    """Dataset class for DNA sequences and labels."""

    def __init__(self, sequences: List[str], labels: List[int], tokenizer: Any, max_length: int = 512):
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

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_classification_data(
    data_path: Path,
    validate_sequences: bool = True,
) -> tuple:
    """Load and validate training, validation, and test data."""
    frames = {}
    for split in ("train", "dev", "test"):
        sequences, labels = load_sequence_records(
            data_path / f"{split}.csv",
            validate=validate_sequences,
        )
        if labels is None:
            raise ValueError(f"{split}.csv must contain a label column")
        frames[split] = pd.DataFrame({"sequence": sequences, "label": labels})
    validate_split_integrity(frames)
    return frames["train"], frames["dev"], frames["test"]

def load_classification_model(
    num_labels: int = 2,
    use_lora: bool = False,
    model_name: str = None,
    lora_config: Dict = None,
    trust_remote_code: bool = True,
) -> tuple:
    """Load DNABERT-2 model for classification."""
    if model_name is None:
        model_name = DEFAULT_CONFIG["model_name"]
    model_name = resolve_model_reference(model_name)

    try:
        # Try newer transformers version
        config = BertConfig.from_pretrained(model_name)
        config.num_labels = num_labels
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            config=config
        )
    except Exception:
        # Fall back to older version
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            num_labels=num_labels
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code
    )

    if use_lora:
        if not PEFT_AVAILABLE:
            raise ImportError("peft package required for LoRA. Install with: pip install peft")

        # Apply LoRA for efficient fine-tuning
        lora_config = lora_config or DEFAULT_CONFIG["lora"]
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=lora_config["r"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            target_modules=lora_config["target_modules"]
        )
        model = get_peft_model(model, peft_config)
        print("LoRA applied to model")

    return model, tokenizer

def compute_classification_metrics(eval_pred) -> Dict[str, float]:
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

def create_datasets(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: Any,
    max_length: int
) -> tuple:
    """Create PyTorch datasets from dataframes."""
    train_dataset = DNADataset(
        train_df['sequence'].tolist(),
        train_df['label'].tolist(),
        tokenizer,
        max_length=max_length
    )

    eval_dataset = DNADataset(
        dev_df['sequence'].tolist(),
        dev_df['label'].tolist(),
        tokenizer,
        max_length=max_length
    )

    test_dataset = DNADataset(
        test_df['sequence'].tolist(),
        test_df['label'].tolist(),
        tokenizer,
        max_length=max_length
    )

    return train_dataset, eval_dataset, test_dataset


def validate_split_integrity(frames: Dict[str, pd.DataFrame]) -> None:
    """Reject duplicate and cross-split sequence leakage."""
    sequence_sets = {}
    for split, frame in frames.items():
        sequences = frame["sequence"].astype(str).str.upper().tolist()
        duplicates = len(sequences) - len(set(sequences))
        if duplicates:
            raise ValueError(
                f"{split} split contains {duplicates} duplicate sequence(s)"
            )
        sequence_sets[split] = set(sequences)

    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = sequence_sets[left] & sequence_sets[right]
        if overlap:
            sample = sorted(overlap)[0][:40]
            raise ValueError(
                f"sequence leakage between {left} and {right}: "
                f"{len(overlap)} exact overlap(s), sample={sample!r}"
            )


def encode_class_labels(
    frames: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, int]]:
    """Map arbitrary integer labels to contiguous model class indices."""
    raw_labels = sorted(
        {
            int(label)
            for frame in frames.values()
            for label in frame["label"].tolist()
        }
    )
    label_to_index = {label: index for index, label in enumerate(raw_labels)}
    encoded = {}
    for split, frame in frames.items():
        encoded_frame = frame.copy()
        encoded_frame["label"] = encoded_frame["label"].map(label_to_index)
        if encoded_frame["label"].isna().any():
            raise ValueError(f"{split} split contains an unmappable label")
        encoded[split] = encoded_frame
    label_map = {
        str(index): int(label) for index, label in enumerate(raw_labels)
    }
    return encoded, label_map


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before creating the model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_classification_artifact(artifact_dir: Path) -> Dict[str, Any]:
    """Verify that a saved classification artifact is complete and non-empty."""
    artifact_dir = Path(artifact_dir)
    config_payload = json.loads((artifact_dir / "config.json").read_text())
    auto_map = config_payload.get("auto_map")
    if auto_map is not None and (
        not isinstance(auto_map, dict) or not auto_map
    ):
        raise RuntimeError(
            f"classification artifact has an empty or invalid auto_map: {artifact_dir}"
        )
    tokenizer_file = (
        "tokenizer.json"
        if (artifact_dir / "tokenizer.json").is_file()
        else "vocab.txt"
    )
    module_files = sorted({
        str(module_reference).split(".", 1)[0] + ".py"
        for module_reference in (auto_map or {}).values()
    })
    required = [
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        tokenizer_file,
        "label_map.json",
        "training_metadata.json",
        *module_files,
    ]
    missing = [name for name in required if not (artifact_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            f"classification artifact is incomplete: missing {missing}"
        )
    empty = [
        name
        for name in required
        if (artifact_dir / name).stat().st_size == 0
    ]
    if empty:
        raise RuntimeError(f"classification artifact has empty files: {empty}")
    return {
        "verified": True,
        "files": {
            path.name: {
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for path in sorted(artifact_dir.iterdir())
            if path.is_file() and path.name != "artifact_manifest.json"
        },
    }


def save_classification_artifact(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    label_map: Dict[str, int],
    config: Dict[str, Any],
    dataset_sizes: Dict[str, int],
    metrics: Dict[str, Any],
    input_dir: Path,
) -> Dict[str, Any]:
    """Persist a complete full-model artifact that prediction can reload."""
    artifact_dir = Path(output_dir) / "model"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = model
    if config.get("use_lora", False):
        if not hasattr(model, "merge_and_unload"):
            raise RuntimeError("LoRA model does not support merge_and_unload")
        model_to_save = model.merge_and_unload()

    model_to_save.save_pretrained(
        artifact_dir,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(artifact_dir)

    source_model_dir = Path(resolve_model_reference(config["model_name"]))
    for filename in (
        "configuration_bert.py",
        "bert_layers.py",
        "bert_padding.py",
        "flash_attn_triton.py",
    ):
        source_file = source_model_dir / filename
        if source_file.is_file():
            shutil.copy2(source_file, artifact_dir / filename)

    (artifact_dir / "label_map.json").write_text(
        json.dumps(label_map, indent=2) + "\n"
    )
    split_hashes = {
        split: _sha256_file(Path(input_dir) / f"{split}.csv")
        for split in ("train", "dev", "test")
    }
    metadata = {
        "seed": config["seed"],
        "num_labels": len(label_map),
        "label_map": label_map,
        "config": config,
        "dataset_sizes": dataset_sizes,
        "split_sha256": split_hashes,
        "metrics": metrics,
    }
    (artifact_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    verification = verify_classification_artifact(artifact_dir)
    manifest = {
        "artifact_dir": str(artifact_dir),
        "model_type": "peft_merged" if config.get("use_lora", False) else "full",
        **verification,
    }
    (artifact_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest

# ==============================================================================
# Main Function (main logic extracted from use case)
# ==============================================================================
def run_classify_dna_sequences(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Fine-tune DNABERT-2 for DNA sequence classification.

    Args:
        input_dir: Path to directory with train.csv, dev.csv, test.csv
        output_dir: Path to save model and results (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - test_accuracy: Final test accuracy
            - model_path: Path to saved model (if saved)
            - results_file: Path to results file
            - metadata: Execution metadata

    Example:
        >>> result = run_classify_dna_sequences(
        ...     input_dir="examples/data",
        ...     output_dir="results/classification",
        ...     epochs=3,
        ...     use_lora=True
        ... )
        >>> print(result['test_accuracy'])
    """
    # Setup configuration
    provided_config = config or {}
    config = load_config_file(None, defaults=DEFAULT_CONFIG)
    config = merge_config(config, provided_config)
    config = merge_config(config, kwargs)
    validate_config(config)

    # Validate inputs
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Check required files
    required_files = ['train.csv', 'dev.csv', 'test.csv']
    for file in required_files:
        if not (input_dir / file).exists():
            raise FileNotFoundError(f"Required file not found: {input_dir / file}")

    # Setup output directory
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path("./results")
        output_dir.mkdir(exist_ok=True)

    print("Loading data...")
    train_df, dev_df, test_df = load_classification_data(
        input_dir,
        validate_sequences=config.get("validate_sequences", True),
    )
    set_global_seed(config["seed"])

    encoded_frames, label_map = encode_class_labels(
        {"train": train_df, "dev": dev_df, "test": test_df}
    )
    train_df = encoded_frames["train"]
    dev_df = encoded_frames["dev"]
    test_df = encoded_frames["test"]
    num_labels = len(label_map)
    print(f"Found {num_labels} unique labels")

    print("Loading model and tokenizer...")
    model, tokenizer = load_classification_model(
        num_labels=num_labels,
        use_lora=config.get("use_lora", False),
        model_name=config.get("model_name"),
        lora_config=config.get("lora"),
        trust_remote_code=config.get("trust_remote_code", True),
    )

    print("Creating datasets...")
    train_dataset, eval_dataset, test_dataset = create_datasets(
        train_df, dev_df, test_df, tokenizer, config["max_length"]
    )

    print(f"Dataset sizes: Train={len(train_dataset)}, Dev={len(eval_dataset)}, Test={len(test_dataset)}")

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer)

    # Training arguments
    requested_device = config.get("device", "auto")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    use_cuda = requested_device == "cuda"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size_train"],
        per_device_eval_batch_size=config["batch_size_eval"],
        warmup_steps=config["warmup_steps"],
        weight_decay=config["weight_decay"],
        learning_rate=config["learning_rate"],
        logging_dir=str(output_dir / 'logs'),
        logging_steps=100,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        no_cuda=not use_cuda,
        fp16=use_cuda,
        seed=config["seed"],
        data_seed=config["seed"],
        save_safetensors=True,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_classification_metrics,
    )

    # Train model
    print("Starting training...")
    trainer.train()

    # Evaluate on test set
    print("Evaluating on test dataset...")
    test_results = trainer.evaluate(test_dataset)
    test_accuracy = test_results['eval_accuracy']
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Get detailed predictions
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
    report = classification_report(y_true, y_pred)
    print(report)

    artifact_manifest = save_classification_artifact(
        model=trainer.model,
        tokenizer=tokenizer,
        output_dir=output_dir,
        label_map=label_map,
        config=config,
        dataset_sizes={
            "train": len(train_dataset),
            "dev": len(eval_dataset),
            "test": len(test_dataset),
        },
        metrics={
            "test_accuracy": float(test_accuracy),
            "classification_report": report,
        },
        input_dir=input_dir,
    )
    model_path = Path(artifact_manifest["artifact_dir"])

    # Save results
    results_file = output_dir / 'test_results.txt'
    with open(results_file, 'w') as f:
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Configuration: {config}\n")
        f.write(f"Dataset sizes: Train={len(train_dataset)}, Dev={len(eval_dataset)}, Test={len(test_dataset)}\n")
        f.write(f"Number of labels: {num_labels}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    print(f"Training completed! Results saved to {output_dir}")

    return {
        "test_accuracy": test_accuracy,
        "classification_report": report,
        "model_path": str(model_path),
        "results_file": str(results_file),
        "artifact_verified": True,
        "artifact_manifest": artifact_manifest,
        "metadata": {
            "num_labels": num_labels,
            "label_map": label_map,
            "seed": config["seed"],
            "dataset_sizes": {
                "train": len(train_dataset),
                "dev": len(eval_dataset),
                "test": len(test_dataset)
            },
            "config": config,
            "input_dir": str(input_dir)
        }
    }

# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--input', '-i', required=True,
                       help='Input directory with train.csv, dev.csv, test.csv')
    parser.add_argument('--output', '-o',
                       help='Output directory to save model and results')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--max_length', type=int, default=None,
                       help='Maximum sequence length')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction,
                       default=None,
                       help='Use LoRA for efficient fine-tuning')
    parser.add_argument('--batch_size_train', type=int, default=None,
                       help='Training batch size')
    parser.add_argument('--batch_size_eval', type=int, default=None,
                       help='Evaluation batch size')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='Optimizer learning rate')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible training')
    parser.add_argument('--device',
                       choices=['auto', 'cuda', 'cpu'],
                       default=None,
                       help='Device to use for training')
    parser.add_argument('--config', '-c',
                       help='Config file (JSON)')

    args = parser.parse_args()

    config = load_config_file(args.config, defaults=DEFAULT_CONFIG)
    overrides = {
        key: value
        for key, value in {
            "epochs": args.epochs,
            "max_length": args.max_length,
            "use_lora": args.use_lora,
            "batch_size_train": args.batch_size_train,
            "batch_size_eval": args.batch_size_eval,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "device": args.device,
        }.items()
        if value is not None
    }

    # Run classification
    try:
        result = run_classify_dna_sequences(
            input_dir=args.input,
            output_dir=args.output,
            config=config,
            **overrides,
        )

        print(f"✅ Success: {result.get('results_file', 'Completed')}")
        print(f"   Test Accuracy: {result['test_accuracy']:.4f}")
        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == '__main__':
    main()
