#!/usr/bin/env python3
"""
Use Case 4: DNA Sequence Prediction/Inference

This script loads a pre-trained DNABERT-2 model and makes predictions on new DNA sequences.
Supports both classification and embedding-based similarity prediction.

Usage:
    python use_case_4_predict_sequence.py --model_path results/ --sequence "ACGT..."
    python use_case_4_predict_sequence.py --model_path results/ --file examples/data/test.csv
"""

import argparse
import os
import csv
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.models.bert.configuration_bert import BertConfig
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lib.model_security import resolve_model_reference, validate_model_directory

def load_model_and_tokenizer(model_path):
    """
    Load fine-tuned model and tokenizer from a directory.

    Args:
        model_path (str): Path to directory containing fine-tuned model

    Returns:
        tuple: (model, tokenizer)
    """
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
    except:
        # Fall back to base model if no fine-tuned model found
        print(f"Could not load model from {model_path}, using base DNABERT-2 model")
        model_name = resolve_model_reference(None)

        try:
            # Try newer transformers version
            config = BertConfig.from_pretrained(model_name)
            config.num_labels = 2  # Default to binary classification
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, trust_remote_code=True, config=config
            )
        except:
            # Fall back to older version
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, trust_remote_code=True, num_labels=2
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        return model, tokenizer

def predict_sequence(sequence, model, tokenizer, max_length=512):
    """
    Make prediction for a single DNA sequence.

    Args:
        sequence (str): DNA sequence to predict
        model: Fine-tuned classification model
        tokenizer: Tokenizer
        max_length (int): Maximum sequence length

    Returns:
        dict: Prediction results with probabilities and predicted class
    """
    # Tokenize sequence
    inputs = tokenizer(
        sequence,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )

    # Make prediction
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

        # Convert to probabilities
        probabilities = F.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()

    return {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'probabilities': probabilities[0].numpy(),
        'all_probabilities': {i: prob.item() for i, prob in enumerate(probabilities[0])}
    }

def predict_batch(sequences, model, tokenizer, max_length=512, batch_size=16):
    """
    Make predictions for multiple sequences in batches.

    Args:
        sequences (list): List of DNA sequences
        model: Classification model
        tokenizer: Tokenizer
        max_length (int): Maximum sequence length
        batch_size (int): Batch size for processing

    Returns:
        list: List of prediction dictionaries
    """
    predictions = []

    for i in range(0, len(sequences), batch_size):
        batch_sequences = sequences[i:i + batch_size]

        # Tokenize batch
        inputs = tokenizer(
            batch_sequences,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )

        # Make predictions
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

            # Convert to probabilities
            probabilities = F.softmax(logits, dim=-1)
            predicted_classes = torch.argmax(probabilities, dim=-1)

            # Process each prediction in the batch
            for j, (pred_class, probs) in enumerate(zip(predicted_classes, probabilities)):
                confidence = probs[pred_class].item()
                predictions.append({
                    'sequence_idx': i + j,
                    'predicted_class': pred_class.item(),
                    'confidence': confidence,
                    'probabilities': probs.numpy(),
                    'all_probabilities': {k: v.item() for k, v in enumerate(probs)}
                })

        print(f"Processed batch {i//batch_size + 1}/{(len(sequences) + batch_size - 1)//batch_size}")

    return predictions

def load_sequences_from_file(file_path):
    """Load sequences from CSV file."""
    sequences = []
    labels = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequences.append(row['sequence'])
            if 'label' in row:
                labels.append(int(row['label']))

    return sequences, labels if labels else None

def calculate_metrics(predictions, true_labels):
    """Calculate accuracy and other metrics if true labels are available."""
    if true_labels is None:
        return None

    predicted_labels = [pred['predicted_class'] for pred in predictions]
    correct = sum(1 for pred, true in zip(predicted_labels, true_labels) if pred == true)
    accuracy = correct / len(true_labels)

    # Calculate per-class accuracy
    from collections import defaultdict
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    for pred, true in zip(predicted_labels, true_labels):
        class_total[true] += 1
        if pred == true:
            class_correct[true] += 1

    class_accuracies = {
        cls: class_correct[cls] / class_total[cls]
        for cls in class_total.keys()
    }

    return {
        'overall_accuracy': accuracy,
        'class_accuracies': class_accuracies,
        'correct_predictions': correct,
        'total_predictions': len(true_labels)
    }

def main():
    parser = argparse.ArgumentParser(description="Make predictions with DNABERT-2")
    parser.add_argument('--model_path', type=str, default='./results',
                        help='Path to fine-tuned model directory')
    parser.add_argument('--sequence', type=str, help='Single DNA sequence to predict')
    parser.add_argument('--file', type=str, help='CSV file with DNA sequences')
    parser.add_argument('--max_length', type=int, default=100, help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for predictions')
    parser.add_argument('--output', type=str, help='Output CSV file for predictions')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold for binary classification')

    args = parser.parse_args()

    if not args.sequence and not args.file:
        print("Error: Must provide either --sequence or --file argument")
        return

    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(args.model_path)

    # Determine number of classes from model
    num_classes = model.config.num_labels
    print(f"Model configured for {num_classes} classes")

    if args.sequence:
        # Single sequence prediction
        print(f"Making prediction for sequence: {args.sequence[:50]}...")

        result = predict_sequence(args.sequence, model, tokenizer, args.max_length)

        print(f"\nPrediction Results:")
        print(f"  Predicted Class: {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  All Probabilities: {result['all_probabilities']}")

        # Binary classification interpretation
        if num_classes == 2:
            if result['confidence'] >= args.threshold:
                decision = "Positive" if result['predicted_class'] == 1 else "Negative"
            else:
                decision = "Uncertain (low confidence)"
            print(f"  Decision: {decision}")

    elif args.file:
        # Batch predictions from file
        print(f"Loading sequences from {args.file}...")
        sequences, true_labels = load_sequences_from_file(args.file)
        print(f"Loaded {len(sequences)} sequences")

        print("Making predictions...")
        predictions = predict_batch(sequences, model, tokenizer, args.max_length, args.batch_size)

        # Calculate metrics if true labels available
        if true_labels:
            metrics = calculate_metrics(predictions, true_labels)
            print(f"\nPerformance Metrics:")
            print(f"  Overall Accuracy: {metrics['overall_accuracy']:.4f}")
            print(f"  Correct Predictions: {metrics['correct_predictions']}/{metrics['total_predictions']}")

            if len(metrics['class_accuracies']) > 1:
                print(f"  Class-wise Accuracies:")
                for cls, acc in metrics['class_accuracies'].items():
                    print(f"    Class {cls}: {acc:.4f}")

        # Show some example predictions
        print(f"\nExample Predictions:")
        for i in range(min(5, len(predictions))):
            pred = predictions[i]
            seq_preview = sequences[i][:30] + "..." if len(sequences[i]) > 30 else sequences[i]
            print(f"  Sequence {i}: {seq_preview}")
            print(f"    Predicted: {pred['predicted_class']} (confidence: {pred['confidence']:.4f})")
            if true_labels:
                print(f"    True Label: {true_labels[i]}")
            print()

        # Save predictions if requested
        if args.output:
            results_df = pd.DataFrame({
                'sequence': sequences,
                'predicted_class': [pred['predicted_class'] for pred in predictions],
                'confidence': [pred['confidence'] for pred in predictions],
                'probabilities': [str(pred['all_probabilities']) for pred in predictions]
            })

            if true_labels:
                results_df['true_label'] = true_labels
                results_df['correct'] = [
                    pred['predicted_class'] == true_label
                    for pred, true_label in zip(predictions, true_labels)
                ]

            results_df.to_csv(args.output, index=False)
            print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()
