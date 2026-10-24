#!/usr/bin/env python3
"""
Script: predict_dna_sequences.py
Description: Load pre-trained DNABERT-2 model and make predictions on DNA sequences

Original Use Case: examples/use_case_4_predict_sequence.py
Dependencies Removed: None (self-contained with fallback to base model)

Usage:
    python scripts/predict_dna_sequences.py --input <input_file> --output <output_file>

Example:
    python scripts/predict_dna_sequences.py --model_path results/uc_002 --input examples/data/test.csv --output results/predictions.csv
    python scripts/predict_dna_sequences.py --sequence "ACGTTAGC..." --model_path results/classification
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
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
from transformers.models.bert.configuration_bert import BertConfig
import torch.nn.functional as F
from lib.model_security import resolve_model_reference, validate_model_directory

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "base_model_name": "zhihan1996/DNABERT-2-117M",
    "default_num_labels": 2,
    "max_length": 512,
    "batch_size": 16,
    "device": "auto",
    "trust_remote_code": True,
    "include_probabilities": True,
    "confidence_threshold": 0.5
}

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_prediction_model(model_path: Optional[Union[str, Path]] = None) -> Tuple[Any, Any]:
    """
    Load model and tokenizer for prediction.

    Args:
        model_path: Path to fine-tuned model directory (optional)

    Returns:
        tuple: (model, tokenizer)
    """
    if model_path:
        try:
            resolved_model_path = validate_model_directory(
                model_path,
                require_safetensors=True,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(resolved_model_path)
            )
            tokenizer = AutoTokenizer.from_pretrained(str(resolved_model_path))
            print(f"Loaded fine-tuned model from {resolved_model_path}")
            return model, tokenizer
        except Exception as e:
            print(f"Could not load model from {model_path}: {e}")
            print("Falling back to base model...")

    # Fall back to base model
    model_name = resolve_model_reference(DEFAULT_CONFIG["base_model_name"])
    print(f"Loading base DNABERT-2 model: {model_name}")

    try:
        # Try newer transformers version
        config = BertConfig.from_pretrained(model_name)
        config.num_labels = DEFAULT_CONFIG["default_num_labels"]
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"],
            config=config
        )
    except Exception:
        # Fall back to older version
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"],
            num_labels=DEFAULT_CONFIG["default_num_labels"]
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=DEFAULT_CONFIG["trust_remote_code"]
    )

    return model, tokenizer

def predict_single_sequence(
    sequence: str,
    model: Any,
    tokenizer: Any,
    device: str = "auto"
) -> Dict[str, Any]:
    """
    Make prediction for a single DNA sequence.

    Args:
        sequence: DNA sequence string
        model: Classification model
        tokenizer: Model tokenizer
        device: Device to use

    Returns:
        Dict with prediction, confidence, and probabilities
    """
    # Set device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    # Tokenize sequence
    inputs = tokenizer(
        sequence,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=DEFAULT_CONFIG["max_length"]
    )

    # Move inputs to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Apply softmax to get probabilities
    probabilities = F.softmax(logits, dim=-1)

    # Get prediction and confidence
    predicted_class = torch.argmax(logits, dim=-1).item()
    confidence = torch.max(probabilities).item()
    all_probs = probabilities.cpu().numpy().flatten()

    return {
        "prediction": predicted_class,
        "confidence": confidence,
        "probabilities": all_probs.tolist(),
        "sequence_length": len(sequence)
    }

def load_sequences_from_csv(file_path: Path) -> Tuple[List[str], Optional[List[int]]]:
    """Load sequences and labels from CSV file."""
    sequences = []
    labels = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequence = row['sequence']
            label = int(row['label']) if 'label' in row else None

            sequences.append(sequence)
            if label is not None:
                labels.append(label)

    return sequences, labels if labels else None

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
                'probabilities': str(pred['probabilities'])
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
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    # Validate inputs
    if not input_file and not sequence:
        raise ValueError("Must provide either input_file or sequence argument")

    if input_file:
        input_file = Path(input_file)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

    # Load model
    print("Loading model and tokenizer...")
    model, tokenizer = load_prediction_model(model_path)
    print("Model loaded successfully!")

    # Process sequences
    sequences = []
    labels = None
    predictions = []

    if sequence:
        # Single sequence prediction
        print(f"Making prediction for sequence: {sequence[:50]}...")
        sequences.append(sequence)
        pred = predict_single_sequence(sequence, model, tokenizer, config.get("device", "auto"))
        predictions.append(pred)

        print(f"Prediction: Class {pred['prediction']} (confidence: {pred['confidence']:.4f})")
        if config.get("include_probabilities", True):
            print(f"Probabilities: {pred['probabilities']}")

    else:
        # File prediction
        print(f"Loading sequences from: {input_file}")
        file_sequences, file_labels = load_sequences_from_csv(input_file)
        sequences = file_sequences
        labels = file_labels

        print(f"Making predictions for {len(sequences)} sequences...")

        # Process sequences
        for i, seq in enumerate(sequences):
            pred = predict_single_sequence(seq, model, tokenizer, config.get("device", "auto"))
            predictions.append(pred)

            if (i + 1) % 10 == 0 or i == len(sequences) - 1:
                print(f"Processed {i + 1}/{len(sequences)} sequences")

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
            "model_path": str(model_path) if model_path else None,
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
                       help='Input CSV file with sequence column')
    parser.add_argument('--sequence', '-s',
                       help='Single DNA sequence to predict')
    parser.add_argument('--model_path', '-m',
                       help='Path to fine-tuned model directory (optional)')
    parser.add_argument('--output', '-o',
                       help='Output CSV file for predictions')
    parser.add_argument('--device',
                       choices=['auto', 'cuda', 'cpu'],
                       default='auto',
                       help='Device to use for computation')
    parser.add_argument('--max_length', type=int, default=512,
                       help='Maximum sequence length for tokenization')
    parser.add_argument('--config', '-c',
                       help='Config file (JSON)')

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Run prediction
    try:
        result = run_predict_dna_sequences(
            input_file=args.input,
            sequence=args.sequence,
            model_path=args.model_path,
            output_file=args.output,
            config=config,
            device=args.device,
            max_length=args.max_length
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
