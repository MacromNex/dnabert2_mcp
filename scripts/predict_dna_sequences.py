#!/usr/bin/env python3
"""
Script: predict_dna_sequences.py
Description: Load pre-trained DNABERT-2 model and make predictions on DNA sequences

Original Use Case: examples/use_case_4_predict_sequence.py
Dependencies Removed: None (requires a complete fine-tuned model artifact)

Usage:
    python scripts/predict_dna_sequences.py --input <input_file> --output <output_file>

Example:
    python scripts/predict_dna_sequences.py --model_path "$DNABERT2_MODEL_ROOTS/classification/model" --input examples/data/test.csv --output results/predictions.csv
    python scripts/predict_dna_sequences.py --sequence "ACGTTAGC..." --model_path "$DNABERT2_MODEL_ROOTS/classification/model"
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import hashlib
import os
import csv
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json

# Essential scientific packages
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
from lib.config import load_config_file, merge_config, validate_config
from lib.io import VALID_DNA_CHARACTERS, load_sequence_records
from lib.model_security import validate_model_directory

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "max_length": 512,
    "batch_size": 16,
    "device": "auto",
    "trust_remote_code": True,
    "validate_sequences": True,
    "include_probabilities": True,
}

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_prediction_model(
    model_path: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any]:
    """
    Load model and tokenizer for prediction.

    Args:
        model_path: Path to fine-tuned model directory (optional)

    Returns:
        tuple: (model, tokenizer)
    """
    runtime_config = {**DEFAULT_CONFIG, **(config or {})}

    if not model_path:
        raise ValueError("model_path is required for prediction")

    resolved_model_path = validate_model_directory(
        model_path,
        require_safetensors=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(resolved_model_path),
        trust_remote_code=runtime_config["trust_remote_code"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(resolved_model_path),
        trust_remote_code=runtime_config["trust_remote_code"],
    )
    print(f"Loaded fine-tuned model from {resolved_model_path}")
    return model, tokenizer


def load_prediction_artifact(
    model_path: Union[str, Path],
) -> Tuple[Path, Dict[str, int]]:
    """Validate a prediction artifact and load its class-index mapping."""
    resolved = validate_model_directory(
        model_path,
        require_safetensors=True,
    )
    verify_artifact_manifest(resolved)
    label_map_path = resolved / "label_map.json"
    if not label_map_path.is_file():
        raise ValueError(f"label_map.json is missing: {resolved}")
    raw = json.loads(label_map_path.read_text())
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"label_map.json must be a non-empty object: {resolved}")
    if any(type(value) is not int for value in raw.values()):
        raise ValueError(f"label_map.json contains non-integer labels: {resolved}")
    label_map = {str(key): value for key, value in raw.items()}
    expected_keys = {str(index) for index in range(len(label_map))}
    if set(label_map) != expected_keys:
        raise ValueError(
            f"label_map.json must use contiguous class indices 0..N-1: {resolved}"
        )
    return resolved, label_map


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact_manifest(artifact_dir: Path) -> Dict[str, Any]:
    """Verify every file recorded in the classification artifact manifest."""
    artifact_dir = Path(artifact_dir).resolve(strict=True)
    manifest_path = artifact_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"artifact_manifest.json is missing: {artifact_dir}")
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files")
    if manifest.get("verified") is not True or not isinstance(files, dict) or not files:
        raise ValueError(f"artifact manifest is invalid: {manifest_path}")

    config_payload = json.loads((artifact_dir / "config.json").read_text())
    auto_map = config_payload.get("auto_map")
    if auto_map is not None and (
        not isinstance(auto_map, dict) or not auto_map
    ):
        raise ValueError(f"artifact has an empty or invalid auto_map: {artifact_dir}")
    tokenizer_file = (
        "tokenizer.json"
        if (artifact_dir / "tokenizer.json").is_file()
        else "vocab.txt"
    )
    module_files = {
        str(reference).split(".", 1)[0] + ".py"
        for reference in (auto_map or {}).values()
    }
    required = {
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "label_map.json",
        "training_metadata.json",
        tokenizer_file,
        *module_files,
    }
    missing_entries = sorted(required - set(files))
    if missing_entries:
        raise ValueError(
            f"artifact manifest is missing required entries {missing_entries}: "
            f"{manifest_path}"
        )

    for name, expected in files.items():
        if Path(name).name != name:
            raise ValueError(f"artifact manifest has unsafe path {name!r}")
        path = artifact_dir / name
        if not path.is_file():
            raise ValueError(f"artifact manifest file is missing: {path}")
        if path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"artifact manifest size mismatch: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"artifact manifest contains an empty file: {path}")
        if _sha256_file(path) != expected.get("sha256"):
            raise ValueError(f"artifact manifest checksum mismatch: {path}")
    return manifest


def model_output_class_count(model: Any) -> int:
    """Return the configured output class count for a classifier."""
    classifier = getattr(model, "classifier", None)
    out_features = getattr(classifier, "out_features", None)
    if isinstance(out_features, int) and not isinstance(out_features, bool):
        return out_features
    config_value = getattr(getattr(model, "config", None), "num_labels", None)
    if isinstance(config_value, int) and not isinstance(config_value, bool):
        return config_value
    raise ValueError("unable to determine model output class count")

def predict_sequence_batch(
    sequences: List[str],
    model: Any,
    tokenizer: Any,
    device: str = "auto",
    max_length: int = 512,
    validate: bool = True,
    label_map: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Make predictions for a non-empty batch of DNA sequences."""
    if not sequences:
        raise ValueError("at least one sequence is required")
    if validate:
        for sequence in sequences:
            if not sequence or set(sequence.upper()) - VALID_DNA_CHARACTERS:
                raise ValueError("sequence contains invalid DNA characters")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    inputs = tokenizer(
        sequences,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=max_length
    )

    # Move inputs to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    probabilities = F.softmax(logits, dim=-1)
    predicted_indices = torch.argmax(probabilities, dim=-1).cpu().tolist()
    confidence_values = torch.max(probabilities, dim=-1).values.cpu().tolist()
    all_probabilities = probabilities.cpu().numpy()

    predictions = []
    for index, sequence in enumerate(sequences):
        predicted_index = predicted_indices[index]
        if label_map:
            key = str(predicted_index)
            if key not in label_map:
                raise RuntimeError(
                    f"predicted class index {predicted_index} is missing from label_map"
                )
            prediction = label_map[key]
        else:
            prediction = predicted_index
        predictions.append(
            {
                "prediction": prediction,
                "confidence": confidence_values[index],
                "probabilities": all_probabilities[index].tolist(),
                "sequence_length": len(sequence),
            }
        )
    return predictions


def predict_single_sequence(
    sequence: str,
    model: Any,
    tokenizer: Any,
    device: str = "auto",
    max_length: int = 512,
    validate: bool = True,
    label_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Make a prediction for one DNA sequence."""
    return predict_sequence_batch(
        [sequence],
        model,
        tokenizer,
        device=device,
        max_length=max_length,
        validate=validate,
        label_map=label_map,
    )[0]

def load_sequences_from_csv(file_path: Path) -> Tuple[List[str], Optional[List[int]]]:
    """Backward-compatible sequence loader."""
    return load_sequence_records(file_path)

def save_predictions(
    predictions: List[Dict],
    sequences: List[str],
    output_file: Path,
    labels: Optional[List[int]] = None
) -> None:
    """Save predictions to CSV file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', newline='') as f:
        fieldnames = ['sequence', 'prediction', 'confidence', 'probabilities']
        if labels is not None:
            fieldnames.extend(['true_label', 'correct'])

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, (seq, pred) in enumerate(zip(sequences, predictions)):
            row = {
                'sequence': seq[:100] + "..." if len(seq) > 100 else seq,
                'prediction': pred['prediction'],
                'confidence': f"{pred['confidence']:.4f}",
                'probabilities': str(pred.get('probabilities', ''))
            }

            if labels is not None:
                true_label = labels[i]
                row['true_label'] = true_label
                row['correct'] = pred['prediction'] == true_label

            writer.writerow(row)

# ==============================================================================
# Main Function (main logic extracted from use case)
# ==============================================================================
def run_predict_dna_sequences(
    input_file: Optional[Union[str, Path]] = None,
    sequence: Optional[str] = None,
    model_path: Optional[Union[str, Path]] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Make predictions on DNA sequences using DNABERT-2.

    Args:
        input_file: Path to CSV file with 'sequence' column (optional)
        sequence: Single DNA sequence string (optional)
        model_path: Path to fine-tuned model directory (optional)
        output_file: Path to save predictions as CSV (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - predictions: List of prediction results
            - accuracy: Overall accuracy (if labels available)
            - class_accuracies: Per-class accuracies (if labels available)
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> # Single sequence
        >>> result = run_predict_dna_sequences(
        ...     sequence="ACGTTAGC",
        ...     model_path="results/classification"
        ... )
        >>> print(result['predictions'][0])

        >>> # CSV file
        >>> result = run_predict_dna_sequences(
        ...     input_file="test.csv",
        ...     model_path="results/classification",
        ...     output_file="predictions.csv"
        ... )
        >>> print(result['accuracy'])
    """
    # Setup configuration
    provided_config = config or {}
    config = load_config_file(None, defaults=DEFAULT_CONFIG)
    config = merge_config(config, provided_config)
    config = merge_config(config, kwargs)
    validate_config(config)

    # Validate inputs
    if input_file and sequence:
        raise ValueError("Provide either input_file or sequence, not both")
    if not input_file and not sequence:
        raise ValueError("Provide either input_file or sequence")
    if not model_path:
        raise ValueError("model_path is required for prediction")

    if input_file:
        input_file = Path(input_file)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        sequences, labels = load_sequence_records(
            input_file,
            validate=bool(config.get("validate_sequences", True)),
        )
    else:
        sequences = [sequence]
        labels = None

    if config.get("validate_sequences", True) and sequence:
        if not sequence or set(sequence.upper()) - VALID_DNA_CHARACTERS:
            raise ValueError("sequence contains invalid DNA characters")

    batch_size = int(config.get("batch_size", 16))
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    resolved_model_path, label_map = load_prediction_artifact(model_path)

    # Load model
    print("Loading model and tokenizer...")
    model, tokenizer = load_prediction_model(
        resolved_model_path,
        config=config,
    )
    class_count = model_output_class_count(model)
    if class_count != len(label_map):
        raise ValueError(
            f"label_map has {len(label_map)} classes but model outputs {class_count}"
        )
    print("Model loaded successfully!")

    # Process sequences
    predictions = []

    if sequence:
        # Single sequence prediction
        print(f"Making prediction for sequence: {sequence[:50]}...")
        pred = predict_single_sequence(
            sequence,
            model,
            tokenizer,
            config.get("device", "auto"),
            max_length=config["max_length"],
            validate=config.get("validate_sequences", True),
            label_map=label_map,
        )
        predictions.append(pred)

        print(f"Prediction: Class {pred['prediction']} (confidence: {pred['confidence']:.4f})")
        if config.get("include_probabilities", True):
            print(f"Probabilities: {pred['probabilities']}")

    else:
        # File prediction
        print(f"Loading sequences from: {input_file}")
        print(f"Making predictions for {len(sequences)} sequences...")

        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            predictions.extend(
                predict_sequence_batch(
                    batch,
                    model,
                    tokenizer,
                    config.get("device", "auto"),
                    max_length=config["max_length"],
                    validate=config.get("validate_sequences", True),
                    label_map=label_map,
                )
            )
            processed = start + len(batch)
            if processed % 10 == 0 or processed == len(sequences):
                print(f"Processed {processed}/{len(sequences)} sequences")

    if not config.get("include_probabilities", True):
        for prediction in predictions:
            prediction.pop("probabilities", None)

    # Calculate accuracy if labels are available
    accuracy = None
    class_accuracies = None
    if labels is not None:
        correct_predictions = sum(1 for pred, true_label in zip(predictions, labels)
                                if pred['prediction'] == true_label)
        accuracy = correct_predictions / len(labels)

        # Per-class accuracy
        unique_labels = sorted(set(labels))
        class_accuracies = {}
        for label in unique_labels:
            class_indices = [i for i, l in enumerate(labels) if l == label]
            if class_indices:
                class_correct = sum(1 for i in class_indices
                                  if predictions[i]['prediction'] == label)
                class_accuracies[label] = class_correct / len(class_indices)

        print(f"\nPrediction Results:")
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{len(labels)})")
        for label, acc in class_accuracies.items():
            label_count = sum(1 for l in labels if l == label)
            print(f"Class {label} Accuracy: {acc:.4f} ({int(acc * label_count)}/{label_count})")

    # Save output if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        save_predictions(predictions, sequences, output_path, labels)
        print(f"Predictions saved to {output_path}")

    # Print summary statistics
    confidence_values = [p['confidence'] for p in predictions]
    print(f"\nSummary:")
    print(f"  Sequences processed: {len(sequences)}")
    print(f"  Average confidence: {np.mean(confidence_values):.4f}")
    print(f"  Min confidence: {np.min(confidence_values):.4f}")
    print(f"  Max confidence: {np.max(confidence_values):.4f}")

    # Count predictions by class
    pred_counts = {}
    for pred in predictions:
        cls = pred['prediction']
        pred_counts[cls] = pred_counts.get(cls, 0) + 1

    print(f"  Prediction distribution:")
    for cls in sorted(pred_counts.keys()):
        print(f"    Class {cls}: {pred_counts[cls]} sequences")

    return {
        "predictions": predictions,
        "accuracy": accuracy,
        "class_accuracies": class_accuracies,
        "sequences": sequences,
        "labels": labels,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "num_sequences": len(sequences),
            "model_path": str(resolved_model_path),
            "backend": "fine_tuned",
            "label_map": label_map,
            "config": config,
            "confidence_stats": {
                "mean": float(np.mean(confidence_values)),
                "min": float(np.min(confidence_values)),
                "max": float(np.max(confidence_values)),
                "std": float(np.std(confidence_values))
            },
            "prediction_distribution": pred_counts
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
    parser.add_argument('--input', '-i',
                       help='Input CSV, TSV, or FASTA file with DNA sequences')
    parser.add_argument('--sequence', '-s',
                       help='Single DNA sequence to predict')
    parser.add_argument('--model_path', '-m', required=True,
                       help='Path to a complete fine-tuned model directory')
    parser.add_argument('--output', '-o',
                       help='Output CSV file for predictions')
    parser.add_argument('--device',
                       choices=['auto', 'cuda', 'cpu'],
                       default=None,
                       help='Device to use for computation')
    parser.add_argument('--max_length', type=int, default=None,
                       help='Maximum sequence length for tokenization')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Number of sequences per inference batch')
    parser.add_argument('--validate_sequences', action=argparse.BooleanOptionalAction,
                       default=None,
                       help='Validate DNA alphabet before model loading')
    parser.add_argument('--config', '-c',
                       help='Config file (JSON)')

    args = parser.parse_args()

    config = load_config_file(args.config, defaults=DEFAULT_CONFIG)
    overrides = {
        key: value
        for key, value in {
            "device": args.device,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "validate_sequences": args.validate_sequences,
        }.items()
        if value is not None
    }

    # Run prediction
    try:
        result = run_predict_dna_sequences(
            input_file=args.input,
            sequence=args.sequence,
            model_path=args.model_path,
            output_file=args.output,
            config=config,
            **overrides,
        )

        print(f"✅ Success: {result.get('output_file', 'Completed')}")
        if result.get('accuracy') is not None:
            print(f"   Overall Accuracy: {result['accuracy']:.4f}")
        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == '__main__':
    main()
