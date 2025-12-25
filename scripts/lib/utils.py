"""
Shared utility functions for MCP scripts.

General utilities extracted and simplified from repo code to minimize dependencies.
"""

from typing import Dict, Any, Union, Optional
import torch

def merge_configs(default: Dict[str, Any], user: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    """Merge configuration dictionaries with priority: kwargs > user > default."""
    config = default.copy()
    if user:
        config.update(user)
    config.update(kwargs)
    return config

def get_device(device_preference: str = "auto") -> str:
    """Get the appropriate device for computation."""
    if device_preference == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    elif device_preference == "cuda":
        if not torch.cuda.is_available():
            print("Warning: CUDA requested but not available. Using CPU.")
            return "cpu"
        return "cuda"
    else:
        return "cpu"

def validate_file_exists(file_path: Union[str, Path]) -> Path:
    """Validate that a file exists and return Path object."""
    from pathlib import Path

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return file_path

def truncate_sequence_for_display(sequence: str, max_length: int = 50) -> str:
    """Truncate sequence for display purposes."""
    if len(sequence) <= max_length:
        return sequence
    return sequence[:max_length] + "..."

def calculate_accuracy(predictions: list, labels: list) -> float:
    """Calculate accuracy given predictions and true labels."""
    if len(predictions) != len(labels):
        raise ValueError("Predictions and labels must have same length")

    correct = sum(1 for pred, label in zip(predictions, labels) if pred == label)
    return correct / len(labels) if labels else 0.0

def calculate_per_class_accuracy(predictions: list, labels: list) -> Dict[int, float]:
    """Calculate per-class accuracy."""
    if len(predictions) != len(labels):
        raise ValueError("Predictions and labels must have same length")

    unique_labels = sorted(set(labels))
    class_accuracies = {}

    for label in unique_labels:
        class_indices = [i for i, l in enumerate(labels) if l == label]
        if class_indices:
            class_correct = sum(1 for i in class_indices if predictions[i] == label)
            class_accuracies[label] = class_correct / len(class_indices)

    return class_accuracies

def format_duration(seconds: float) -> str:
    """Format duration in seconds to human readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def print_progress(current: int, total: int, item_name: str = "items"):
    """Print progress information."""
    percentage = (current / total) * 100
    print(f"Processed {current}/{total} {item_name} ({percentage:.1f}%)")

def validate_dna_sequence(sequence: str) -> bool:
    """Validate that a string contains only valid DNA characters."""
    valid_chars = set('ATCGN')  # Include N for unknown bases
    return all(c.upper() in valid_chars for c in sequence)

def get_sequence_info(sequence: str) -> Dict[str, Any]:
    """Get information about a DNA sequence."""
    return {
        "length": len(sequence),
        "gc_content": calculate_gc_content(sequence),
        "valid_dna": validate_dna_sequence(sequence)
    }

def calculate_gc_content(sequence: str) -> float:
    """Calculate GC content of a DNA sequence."""
    sequence = sequence.upper()
    gc_count = sequence.count('G') + sequence.count('C')
    total_bases = sum(1 for c in sequence if c in 'ATCG')
    return gc_count / total_bases if total_bases > 0 else 0.0