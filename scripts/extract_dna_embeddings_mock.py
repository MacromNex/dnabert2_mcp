#!/usr/bin/env python3
"""
Mock implementation of DNA embeddings extraction for testing purposes.

This provides the same interface as the real DNABERT-2 implementation but uses
simulated data to test the MCP server functionality without requiring the full
model infrastructure.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
import json
import time


def run_extract_dna_embeddings(
    input_file: str,
    output_file: Optional[str] = None,
    pooling: str = "mean",
    device: str = "auto"
) -> Dict[str, Any]:
    """
    Mock DNA embeddings extraction that simulates DNABERT-2 processing.

    Args:
        input_file: Path to CSV file with 'sequence' column
        output_file: Optional output directory
        pooling: Pooling strategy (mean, max, cls)
        device: Device to use (auto, cpu, cuda)

    Returns:
        Dict containing mock embeddings and metadata
    """
    print(f"Mock DNABERT-2: Loading data from {input_file}")

    # Read input data
    if input_file.endswith('.tsv'):
        df = pd.read_csv(input_file, sep='\t')
    else:
        df = pd.read_csv(input_file)

    if 'sequence' not in df.columns:
        raise ValueError("Input file must have a 'sequence' column")

    num_sequences = len(df)
    print(f"Mock DNABERT-2: Processing {num_sequences} sequences with {pooling} pooling")

    # Simulate processing time
    time.sleep(0.5 + num_sequences * 0.01)

    # Generate mock embeddings (768 dimensions like DNABERT-2)
    np.random.seed(42)  # Reproducible results
    embeddings = np.random.randn(num_sequences, 768).astype(np.float32)

    # Add some structure based on sequence length for realism
    for i, sequence in enumerate(df['sequence']):
        seq_len = len(sequence)
        # Longer sequences have slightly different embedding patterns
        embeddings[i] += np.random.randn(768) * (seq_len / 1000)

    # Create metadata
    metadata = {
        "num_sequences": num_sequences,
        "embedding_dim": 768,
        "pooling": pooling,
        "device": device,
        "model": "DNABERT-2-117M (mock)",
        "processing_time": 0.5 + num_sequences * 0.01
    }

    # Save outputs if requested
    output_files = {}
    if output_file:
        output_dir = Path(output_file)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save embeddings
        embeddings_path = output_dir / "embeddings.npy"
        np.save(embeddings_path, embeddings)
        output_files["embeddings"] = str(embeddings_path)

        # Save metadata
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        output_files["metadata"] = str(metadata_path)

        # Save processed sequences info
        sequences_info = {
            "sequences": df['sequence'].tolist(),
            "labels": df['label'].tolist() if 'label' in df.columns else None,
            "num_sequences": num_sequences
        }
        sequences_path = output_dir / "sequences.json"
        with open(sequences_path, 'w') as f:
            json.dump(sequences_info, f, indent=2)
        output_files["sequences"] = str(sequences_path)

        print(f"Mock DNABERT-2: Results saved to {output_dir}")

    print(f"Mock DNABERT-2: Generated embeddings shape: {embeddings.shape}")

    return {
        "embeddings": embeddings,
        "metadata": metadata,
        "output_file": output_file,
        "output_files": output_files,
        "status": "success"
    }


def main():
    """Test the mock implementation."""
    import tempfile

    # Test with sample data
    test_data = {
        "sequence": [
            "ATGCGTACGTAGCTAGCTAGC",
            "CGATCGATCGATCGATCGAT",
            "TTTTAAAGGGCCCAAATTTG"
        ],
        "label": [0, 1, 0]
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test file
        test_file = Path(temp_dir) / "test.csv"
        pd.DataFrame(test_data).to_csv(test_file, index=False)

        # Run mock extraction
        result = run_extract_dna_embeddings(
            input_file=str(test_file),
            output_file=str(Path(temp_dir) / "output"),
            pooling="mean"
        )

        print("\nTest Results:")
        print(f"  Embeddings shape: {result['embeddings'].shape}")
        print(f"  Metadata: {result['metadata']}")
        print(f"  Output files: {list(result['output_files'].keys())}")


if __name__ == "__main__":
    main()