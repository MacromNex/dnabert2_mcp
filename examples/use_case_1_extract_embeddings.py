#!/usr/bin/env python3
"""
Use Case 1: DNA Sequence Embedding Extraction

This script extracts embeddings from DNA sequences using DNABERT-2.
It supports both mean and max pooling strategies for sequence representation.

Usage:
    python use_case_1_extract_embeddings.py --sequence "ACGTTAGC..." --pooling mean
    python use_case_1_extract_embeddings.py --file examples/data/test.csv --output embeddings.npy
"""

import argparse
import csv
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from transformers.models.bert.configuration_bert import BertConfig
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lib.model_security import resolve_model_reference

def load_model():
    """Load DNABERT-2 model and tokenizer."""
    model_name = resolve_model_reference(None)
    try:
        # Try newer transformers version first
        config = BertConfig.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, config=config)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except:
        # Fall back to older version
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    return model, tokenizer

def extract_embedding(sequence, model, tokenizer, pooling='mean'):
    """
    Extract embedding from a single DNA sequence.

    Args:
        sequence (str): DNA sequence
        model: DNABERT-2 model
        tokenizer: DNABERT-2 tokenizer
        pooling (str): 'mean' or 'max' pooling strategy

    Returns:
        numpy.ndarray: 768-dimensional embedding vector
    """
    # Tokenize the sequence
    inputs = tokenizer(sequence, return_tensors='pt')["input_ids"]

    # Get model output
    with torch.no_grad():
        hidden_states = model(inputs)[0]  # [1, sequence_length, 768]

    # Apply pooling
    if pooling == 'mean':
        embedding = torch.mean(hidden_states[0], dim=0)
    elif pooling == 'max':
        embedding = torch.max(hidden_states[0], dim=0)[0]
    else:
        raise ValueError(f"Unsupported pooling strategy: {pooling}")

    return embedding.numpy()

def process_csv_file(file_path, model, tokenizer, pooling='mean'):
    """
    Process CSV file with DNA sequences and extract embeddings.

    Args:
        file_path (str): Path to CSV file with 'sequence' column
        model: DNABERT-2 model
        tokenizer: DNABERT-2 tokenizer
        pooling (str): Pooling strategy

    Returns:
        tuple: (sequences, labels, embeddings)
    """
    sequences = []
    labels = []
    embeddings = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequence = row['sequence']
            label = int(row['label']) if 'label' in row else None

            # Extract embedding
            embedding = extract_embedding(sequence, model, tokenizer, pooling)

            sequences.append(sequence)
            if label is not None:
                labels.append(label)
            embeddings.append(embedding)

            print(f"Processed sequence of length {len(sequence)}")

    return sequences, labels, np.array(embeddings)

def main():
    parser = argparse.ArgumentParser(description="Extract DNA sequence embeddings using DNABERT-2")
    parser.add_argument('--sequence', type=str, help='Single DNA sequence to process')
    parser.add_argument('--file', type=str, help='CSV file with DNA sequences')
    parser.add_argument('--pooling', type=str, choices=['mean', 'max'], default='mean',
                        help='Pooling strategy for embedding extraction')
    parser.add_argument('--output', type=str, help='Output file to save embeddings (.npy)')

    args = parser.parse_args()

    if not args.sequence and not args.file:
        print("Error: Must provide either --sequence or --file argument")
        return

    print("Loading DNABERT-2 model...")
    model, tokenizer = load_model()
    print("Model loaded successfully!")

    if args.sequence:
        # Process single sequence
        print(f"Processing sequence: {args.sequence[:50]}...")
        embedding = extract_embedding(args.sequence, model, tokenizer, args.pooling)
        print(f"Embedding shape: {embedding.shape}")
        print(f"Embedding (first 10 values): {embedding[:10]}")

        if args.output:
            np.save(args.output, embedding)
            print(f"Embedding saved to {args.output}")

    elif args.file:
        # Process CSV file
        print(f"Processing file: {args.file}")
        sequences, labels, embeddings = process_csv_file(args.file, model, tokenizer, args.pooling)

        print(f"Processed {len(sequences)} sequences")
        print(f"Embeddings shape: {embeddings.shape}")

        if args.output:
            np.save(args.output, embeddings)
            print(f"Embeddings saved to {args.output}")

        # Show some statistics
        print(f"Embedding statistics:")
        print(f"  Mean: {np.mean(embeddings, axis=0)[:5]}...")
        print(f"  Std:  {np.std(embeddings, axis=0)[:5]}...")

if __name__ == "__main__":
    main()
