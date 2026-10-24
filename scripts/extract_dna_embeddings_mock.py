#!/usr/bin/env python3
"""
Mock implementation of DNA embeddings extraction for testing purposes.

This provides the same interface as the real DNABERT-2 implementation but uses
simulated data to test the MCP server functionality without requiring the full
model infrastructure.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import json
import hashlib
import time
import csv
from lib.io import load_sequence_records


def _mock_embedding(sequence: str, pooling: str, dimension: int = 768) -> np.ndarray:
    payload = f"{pooling}:{sequence}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(seed).standard_normal(dimension).astype(np.float32)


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

    sequences, labels = load_sequence_records(input_file)
    num_sequences = len(sequences)
    print(f"Mock DNABERT-2: Processing {num_sequences} sequences with {pooling} pooling")

    # Simulate processing time
    time.sleep(0.5 + num_sequences * 0.01)

    embeddings = np.stack(
        [_mock_embedding(sequence, pooling) for sequence in sequences]
    )

    # Create metadata
    metadata = {
        "num_sequences": num_sequences,
        "embedding_dim": 768,
        "pooling": pooling,
        "device": device,
        "model": "DNABERT-2-117M (mock)",
        "backend": "mock",
        "processing_time": 0.5 + num_sequences * 0.01
    }

    # Save outputs if requested
    output_files = {}
    if output_file:
        embeddings_path = Path(output_file)
        if embeddings_path.suffix.lower() != ".npy":
            embeddings_path = Path(str(embeddings_path) + ".npy")
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        if embeddings_path.is_symlink():
            raise ValueError(f"refusing to overwrite symlink: {embeddings_path}")

        np.save(embeddings_path, embeddings)
        output_files["embeddings"] = str(embeddings_path)

        metadata_path = embeddings_path.with_suffix(".metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        output_files["metadata"] = str(metadata_path)

        # Save processed sequences info
        sequences_info = {
            "sequences": sequences,
            "labels": labels,
            "num_sequences": num_sequences
        }
        sequences_path = embeddings_path.with_suffix(".sequences.json")
        with open(sequences_path, 'w') as f:
            json.dump(sequences_info, f, indent=2)
        output_files["sequences"] = str(sequences_path)

        print(f"Mock DNABERT-2: Results saved to {embeddings_path}")

    print(f"Mock DNABERT-2: Generated embeddings shape: {embeddings.shape}")

    return {
        "embeddings": embeddings,
        "metadata": metadata,
        "output_file": str(embeddings_path) if output_file else None,
        "output_files": output_files,
        "status": "success"
    }


def main():
    """Test the mock implementation."""
    import tempfile

    test_rows = [
        ("ATGCGTACGTAGCTAGCTAGC", 0),
        ("CGATCGATCGATCGATCGAT", 1),
        ("TTTTAAAGGGCCCAAATTTG", 0),
    ]

    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test file
        test_file = Path(temp_dir) / "test.csv"
        with test_file.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence", "label"])
            writer.writerows(test_rows)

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
