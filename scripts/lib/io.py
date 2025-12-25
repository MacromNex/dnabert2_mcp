"""
Shared I/O functions for MCP scripts.

These are extracted and simplified from repo code to minimize dependencies.
"""

import csv
import json
from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict, Any
import numpy as np

def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON configuration file."""
    with open(file_path) as f:
        return json.load(f)

def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save data to JSON file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def load_sequences_csv(file_path: Union[str, Path]) -> Tuple[List[str], Optional[List[int]]]:
    """
    Load DNA sequences and optional labels from CSV file.

    Args:
        file_path: Path to CSV file with 'sequence' column and optional 'label' column

    Returns:
        Tuple of (sequences, labels). Labels is None if no 'label' column found.
    """
    sequences = []
    labels = []
    has_labels = False

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)

        # Check if labels column exists
        fieldnames = reader.fieldnames or []
        has_labels = 'label' in fieldnames

        for row in reader:
            sequences.append(row['sequence'])
            if has_labels:
                labels.append(int(row['label']))

    return sequences, labels if has_labels else None

def save_embeddings(embeddings: np.ndarray, file_path: Union[str, Path]) -> None:
    """Save embeddings to numpy file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(file_path, embeddings)

def save_similarity_matrix(matrix: np.ndarray, file_path: Union[str, Path]) -> None:
    """Save similarity matrix to numpy file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(file_path, matrix)

def save_predictions_csv(
    predictions: List[Dict[str, Any]],
    sequences: List[str],
    file_path: Union[str, Path],
    labels: Optional[List[int]] = None
) -> None:
    """Save predictions to CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'w', newline='') as f:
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

def ensure_output_dir(output_path: Union[str, Path]) -> Path:
    """Create output directory if it doesn't exist."""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path