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
from lib.config import load_config_file, merge_config, validate_config
from lib.io import VALID_DNA_CHARACTERS, load_sequence_records
from lib.model_security import resolve_model_reference

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "zhihan1996/DNABERT-2-117M",
    "pooling": "mean",
    "max_length": 512,
    "batch_size": 16,
    "validate_sequences": True,
    "trust_remote_code": True,
    "device": "auto"  # auto, cuda, cpu
}

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_dnabert_model(
    model_name: str = None,
    device: str = "auto",
    trust_remote_code: bool = True,
) -> Tuple[Any, Any]:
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
            trust_remote_code=trust_remote_code,
            config=config
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        )
    except Exception:
        # Fall back to older version
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        )

    # Set device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return model, tokenizer

def _pool_hidden_states(hidden_states, attention_mask, pooling: str):
    mask = attention_mask[0].bool()
    token_states = hidden_states[0]
    if pooling == "cls":
        return token_states[0]
    if pooling == "mean":
        masked = token_states[mask]
        return masked.mean(dim=0)
    if pooling == "max":
        masked = token_states[mask]
        return masked.max(dim=0).values
    raise ValueError(f"Unsupported pooling strategy: {pooling}")


def extract_single_embedding(
    sequence: str,
    model: Any,
    tokenizer: Any,
    pooling: str = "mean",
    max_length: int = 512,
    validate: bool = True,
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
    if validate and (
        not sequence or set(sequence.upper()) - VALID_DNA_CHARACTERS
    ):
        raise ValueError("sequence contains invalid DNA characters")

    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        hidden_states = model(**inputs)[0]

    embedding = _pool_hidden_states(hidden_states, inputs["attention_mask"], pooling)

    return embedding.cpu().numpy()


def extract_batch_embeddings(
    sequences: List[str],
    model: Any,
    tokenizer: Any,
    pooling: str = "mean",
    max_length: int = 512,
    batch_size: int = 16,
    validate: bool = True,
) -> np.ndarray:
    """Extract embeddings in bounded batches while honoring the attention mask."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    device = next(model.parameters()).device
    embeddings: List[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        if validate:
            for sequence in batch:
                if not sequence or set(sequence.upper()) - VALID_DNA_CHARACTERS:
                    raise ValueError("sequence contains invalid DNA characters")
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            hidden_states = model(**inputs)[0]
        mask = inputs["attention_mask"]
        for index in range(hidden_states.shape[0]):
            row = _pool_hidden_states(
                hidden_states[index : index + 1],
                mask[index : index + 1],
                pooling,
            )
            embeddings.append(row.cpu().numpy())
    return np.asarray(embeddings)

def load_csv_sequences(file_path: Path) -> Tuple[List[str], List[Optional[int]]]:
    """Backward-compatible wrapper around the shared sequence loader."""
    sequences, labels = load_sequence_records(file_path)
    return sequences, labels if labels is not None else [None] * len(sequences)

def save_embeddings(embeddings: np.ndarray, file_path: Path) -> None:
    """Save embeddings to numpy file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {file_path}")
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

    if input_file:
        input_file = Path(input_file)
        sequences, parsed_labels = load_sequence_records(
            input_file,
            validate=bool(config.get("validate_sequences", True)),
        )
        labels = parsed_labels or [None] * len(sequences)
    else:
        if config.get("validate_sequences", True) and (
            not sequence or set(sequence.upper()) - VALID_DNA_CHARACTERS
        ):
            raise ValueError("sequence contains invalid DNA characters")
        sequences = [sequence]
        labels = [None]

    # Load model
    print("Loading DNABERT-2 model...")
    model, tokenizer = load_dnabert_model(
        model_name=config.get("model_name"),
        device=config.get("device", "auto"),
        trust_remote_code=config.get("trust_remote_code", True),
    )
    print("Model loaded successfully!")

    if sequence:
        print(f"Processing sequence: {sequence[:50]}...")
        embeddings = extract_single_embedding(
            sequence,
            model,
            tokenizer,
            config["pooling"],
            max_length=config["max_length"],
            validate=config.get("validate_sequences", True),
        ).reshape(1, -1)
    else:
        print(f"Processing file: {input_file}")
        embeddings = extract_batch_embeddings(
            sequences,
            model,
            tokenizer,
            pooling=config["pooling"],
            max_length=config["max_length"],
            batch_size=config["batch_size"],
            validate=config.get("validate_sequences", True),
        )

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
            "backend": "transformers",
            "model_name": config.get("model_name"),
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
                       help='Input CSV, TSV, or FASTA file with DNA sequences')
    parser.add_argument('--sequence', '-s',
                       help='Single DNA sequence to process')
    parser.add_argument('--output', '-o',
                       help='Output file path (.npy)')
    parser.add_argument('--pooling',
                       choices=['cls', 'mean', 'max'],
                       default=None,
                       help='Pooling strategy for embedding extraction')
    parser.add_argument('--device',
                       choices=['auto', 'cuda', 'cpu'],
                       default=None,
                       help='Device to use for computation')
    parser.add_argument('--max_length', type=int, default=None,
                       help='Maximum tokenized sequence length')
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
            "pooling": args.pooling,
            "device": args.device,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "validate_sequences": args.validate_sequences,
        }.items()
        if value is not None
    }

    # Run extraction
    try:
        result = run_extract_dna_embeddings(
            input_file=args.input,
            sequence=args.sequence,
            output_file=args.output,
            config=config,
            **overrides,
        )

        print(f"✅ Success: {result.get('output_file', 'Completed')}")
        print(f"   Embeddings shape: {result['embeddings'].shape}")
        return result

    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == '__main__':
    main()
