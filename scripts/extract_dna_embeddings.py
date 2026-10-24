#!/usr/bin/env python3
"""
Script: extract_dna_embeddings.py
Description: Extract DNA sequence embeddings using DNABERT-2

Original Use Case: examples/use_case_1_extract_embeddings.py
Dependencies Removed: None (self-contained)

Usage:
    python scripts/extract_dna_embeddings.py --input <input_file> --output <output_file>

Example:
    python scripts/extract_dna_embeddings.py --input examples/data/test.csv --output results/embeddings.npy
    python scripts/extract_dna_embeddings.py --sequence "ACGTTAGC..." --pooling mean
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import csv
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json

# Essential scientific packages
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from transformers.models.bert.configuration_bert import BertConfig
from lib.model_security import resolve_model_reference

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "zhihan1996/DNABERT-2-117M",
    "pooling": "mean",
    "max_length": 512,
    "trust_remote_code": True,
    "device": "auto"  # auto, cuda, cpu
}

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_dnabert_model(model_name: str = None, device: str = "auto") -> Tuple[Any, Any]:
    """
    Load DNABERT-2 model and tokenizer.

    Args:
        model_name: Model name or path
        device: Device to use ('auto', 'cuda', 'cpu')

    Returns:
        tuple: (model, tokenizer)
    """
    if model_name is None:
        model_name = DEFAULT_CONFIG["model_name"]
    model_name = resolve_model_reference(model_name)

    try:
        # Try newer transformers version first
        config = BertConfig.from_pretrained(model_name)
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"],
            config=config
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"]
        )
    except Exception:
        # Fall back to older version
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"]
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=DEFAULT_CONFIG["trust_remote_code"]
        )

    # Set device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return model, tokenizer

def extract_single_embedding(
    sequence: str,
    model: Any,
    tokenizer: Any,
    pooling: str = "mean"
) -> np.ndarray:
    """
    Extract embedding from a single DNA sequence.

    Args:
        sequence: DNA sequence string
        model: DNABERT-2 model
        tokenizer: DNABERT-2 tokenizer
        pooling: 'mean' or 'max' pooling strategy

    Returns:
        768-dimensional embedding vector
    """
    # Tokenize the sequence
    inputs = tokenizer(sequence, return_tensors='pt')["input_ids"]

    # Move to same device as model
    device = next(model.parameters()).device
    inputs = inputs.to(device)

    # Get model output
    with torch.no_grad():
        hidden_states = model(inputs)[0]  # [1, sequence_length, 768]

    # Apply pooling
    if pooling == "mean":
        embedding = torch.mean(hidden_states[0], dim=0)
    elif pooling == "max":
        embedding = torch.max(hidden_states[0], dim=0)[0]
    else:
        raise ValueError(f"Unsupported pooling strategy: {pooling}")

    return embedding.cpu().numpy()

def load_csv_sequences(file_path: Path) -> Tuple[List[str], List[Optional[int]]]:
    """Load DNA sequences from CSV file. Inlined from repo I/O."""
    sequences = []
    labels = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequence = row['sequence']
            label = int(row['label']) if 'label' in row else None

            sequences.append(sequence)
            labels.append(label)

    return sequences, labels

def save_embeddings(embeddings: np.ndarray, file_path: Path) -> None:
    """Save embeddings to numpy file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(file_path, embeddings)

# ==============================================================================
# Main Function (main logic extracted from use case)
# ==============================================================================
def run_extract_dna_embeddings(
    input_file: Optional[Union[str, Path]] = None,
    sequence: Optional[str] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Extract DNA sequence embeddings using DNABERT-2.

    Args:
        input_file: Path to CSV file with 'sequence' column (optional)
        sequence: Single DNA sequence string (optional)
        output_file: Path to save embeddings as .npy file (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters (pooling, device, etc.)

    Returns:
        Dict containing:
            - embeddings: Numpy array of embeddings
            - sequences: List of processed sequences
            - labels: List of labels (if available)
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> # Single sequence
        >>> result = run_extract_dna_embeddings(sequence="ACGTTAGC", pooling="mean")
        >>> print(result['embeddings'].shape)  # (768,)

        >>> # CSV file
        >>> result = run_extract_dna_embeddings(
        ...     input_file="test.csv",
        ...     output_file="embeddings.npy"
        ... )
        >>> print(result['output_file'])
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
    print("Loading DNABERT-2 model...")
    model, tokenizer = load_dnabert_model(
        model_name=config.get("model_name"),
        device=config.get("device", "auto")
    )
    print("Model loaded successfully!")

    # Process sequences
    embeddings_list = []
    sequences = []
    labels = []

    if sequence:
        # Process single sequence
        print(f"Processing sequence: {sequence[:50]}...")
        embedding = extract_single_embedding(sequence, model, tokenizer, config["pooling"])
        embeddings_list.append(embedding)
        sequences.append(sequence)
        labels.append(None)

    elif input_file:
        # Process CSV file
        print(f"Processing file: {input_file}")
        file_sequences, file_labels = load_csv_sequences(input_file)

        for seq, label in zip(file_sequences, file_labels):
            embedding = extract_single_embedding(seq, model, tokenizer, config["pooling"])
            embeddings_list.append(embedding)
            sequences.append(seq)
            labels.append(label)
            print(f"Processed sequence of length {len(seq)}")

    # Convert to numpy array
    embeddings = np.array(embeddings_list)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    print(f"Processed {len(sequences)} sequences")
    print(f"Embeddings shape: {embeddings.shape}")

    # Save output if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        save_embeddings(embeddings, output_path)
        print(f"Embeddings saved to {output_path}")

    # Statistics for multiple sequences
    if len(sequences) > 1:
        print("Embedding statistics:")
        print(f"  Mean: {np.mean(embeddings, axis=0)[:5]}...")
        print(f"  Std:  {np.std(embeddings, axis=0)[:5]}...")

    return {
        "embeddings": embeddings,
        "sequences": sequences,
        "labels": [l for l in labels if l is not None] or None,
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "num_sequences": len(sequences),
            "embedding_dim": embeddings.shape[-1],
            "config": config,
            "input_file": str(input_file) if input_file else None,
            "sequence_provided": sequence is not None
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
                       help='Single DNA sequence to process')
    parser.add_argument('--output', '-o',
                       help='Output file path (.npy)')
    parser.add_argument('--pooling',
                       choices=['mean', 'max'],
                       default='mean',
                       help='Pooling strategy for embedding extraction')
    parser.add_argument('--device',
                       choices=['auto', 'cuda', 'cpu'],
                       default='auto',
                       help='Device to use for computation')
    parser.add_argument('--config', '-c',
                       help='Config file (JSON)')

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Run extraction
    try:
        result = run_extract_dna_embeddings(
            input_file=args.input,
            sequence=args.sequence,
            output_file=args.output,
            config=config,
            pooling=args.pooling,
            device=args.device
        )

        print(f"✅ Success: {result.get('output_file', 'Completed')}")
        print(f"   Embeddings shape: {result['embeddings'].shape}")
        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == '__main__':
    main()
