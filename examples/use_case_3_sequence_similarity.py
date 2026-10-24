#!/usr/bin/env python3
"""
Use Case 3: DNA Sequence Similarity Analysis

This script computes similarity between DNA sequences using DNABERT-2 embeddings.
Supports cosine similarity, euclidean distance, and clustering analysis.

Usage:
    python use_case_3_sequence_similarity.py --file examples/data/test.csv --metric cosine
    python use_case_3_sequence_similarity.py --seq1 "ACGT..." --seq2 "TGCA..." --all_metrics
"""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from transformers.models.bert.configuration_bert import BertConfig
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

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
    """Extract embedding from a single DNA sequence."""
    inputs = tokenizer(sequence, return_tensors='pt')["input_ids"]

    with torch.no_grad():
        hidden_states = model(inputs)[0]  # [1, sequence_length, 768]

    if pooling == 'mean':
        embedding = torch.mean(hidden_states[0], dim=0)
    elif pooling == 'max':
        embedding = torch.max(hidden_states[0], dim=0)[0]
    else:
        raise ValueError(f"Unsupported pooling strategy: {pooling}")

    return embedding.numpy()

def compute_pairwise_similarity(embeddings, metric='cosine'):
    """
    Compute pairwise similarity matrix.

    Args:
        embeddings (np.ndarray): Array of embeddings (n_samples, n_features)
        metric (str): 'cosine' or 'euclidean'

    Returns:
        np.ndarray: Pairwise similarity/distance matrix
    """
    if metric == 'cosine':
        return cosine_similarity(embeddings)
    elif metric == 'euclidean':
        return euclidean_distances(embeddings)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

def find_most_similar(embeddings, sequences, target_idx, metric='cosine', top_k=5):
    """
    Find most similar sequences to a target sequence.

    Args:
        embeddings (np.ndarray): All embeddings
        sequences (list): All sequences
        target_idx (int): Index of target sequence
        metric (str): Similarity metric
        top_k (int): Number of top similar sequences to return

    Returns:
        list: List of (index, similarity_score, sequence) tuples
    """
    target_embedding = embeddings[target_idx:target_idx+1]

    if metric == 'cosine':
        similarities = cosine_similarity(target_embedding, embeddings)[0]
        # Sort in descending order (higher is more similar)
        sorted_indices = np.argsort(similarities)[::-1]
    elif metric == 'euclidean':
        distances = euclidean_distances(target_embedding, embeddings)[0]
        # Sort in ascending order (lower is more similar)
        sorted_indices = np.argsort(distances)
        similarities = 1 / (1 + distances)  # Convert to similarity

    results = []
    for i in range(min(top_k + 1, len(sorted_indices))):  # +1 to exclude self
        idx = sorted_indices[i]
        if idx != target_idx:  # Skip self
            results.append((idx, similarities[idx], sequences[idx]))
        if len(results) == top_k:
            break

    return results

def perform_clustering(embeddings, sequences, n_clusters=2, random_state=42):
    """
    Perform K-means clustering on embeddings.

    Args:
        embeddings (np.ndarray): Sequence embeddings
        sequences (list): DNA sequences
        n_clusters (int): Number of clusters
        random_state (int): Random state for reproducibility

    Returns:
        tuple: (cluster_labels, kmeans_model)
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    cluster_labels = kmeans.fit_predict(embeddings)

    return cluster_labels, kmeans

def visualize_embeddings(embeddings, labels=None, cluster_labels=None, output_file=None):
    """
    Visualize embeddings using PCA.

    Args:
        embeddings (np.ndarray): High-dimensional embeddings
        labels (list): True labels for sequences
        cluster_labels (list): Cluster assignments
        output_file (str): Path to save plot
    """
    # Reduce dimensionality to 2D using PCA
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(embeddings)

    plt.figure(figsize=(12, 5))

    # Plot 1: Color by true labels (if available)
    if labels is not None:
        plt.subplot(1, 2, 1)
        unique_labels = list(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

        for i, label in enumerate(unique_labels):
            mask = np.array(labels) == label
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       c=[colors[i]], label=f'Class {label}', alpha=0.7)

        plt.title('DNA Sequences by True Labels')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.legend()

    # Plot 2: Color by clusters
    if cluster_labels is not None:
        plt.subplot(1, 2, 2 if labels is not None else 1)
        unique_clusters = list(set(cluster_labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

        for i, cluster in enumerate(unique_clusters):
            mask = np.array(cluster_labels) == cluster
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       c=[colors[i]], label=f'Cluster {cluster}', alpha=0.7)

        plt.title('DNA Sequences by Clusters')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.legend()

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")
    else:
        plt.show()

def load_sequences_from_file(file_path):
    """Load sequences and labels from CSV file."""
    sequences = []
    labels = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequences.append(row['sequence'])
            if 'label' in row:
                labels.append(int(row['label']))

    return sequences, labels if labels else None

def main():
    parser = argparse.ArgumentParser(description="Analyze DNA sequence similarity using DNABERT-2")
    parser.add_argument('--file', type=str, help='CSV file with DNA sequences')
    parser.add_argument('--seq1', type=str, help='First DNA sequence for pairwise comparison')
    parser.add_argument('--seq2', type=str, help='Second DNA sequence for pairwise comparison')
    parser.add_argument('--metric', type=str, choices=['cosine', 'euclidean'], default='cosine',
                        help='Similarity metric to use')
    parser.add_argument('--all_metrics', action='store_true',
                        help='Compute all available metrics')
    parser.add_argument('--clusters', type=int, default=2,
                        help='Number of clusters for K-means clustering')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of most similar sequences to show')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualization plots')
    parser.add_argument('--output_dir', type=str, default='./similarity_results',
                        help='Directory to save results')

    args = parser.parse_args()

    # Create output directory
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading DNABERT-2 model...")
    model, tokenizer = load_model()
    print("Model loaded successfully!")

    if args.seq1 and args.seq2:
        # Pairwise comparison of two sequences
        print("Computing similarity between two sequences...")

        emb1 = extract_embedding(args.seq1, model, tokenizer)
        emb2 = extract_embedding(args.seq2, model, tokenizer)

        embeddings = np.vstack([emb1, emb2])

        if args.all_metrics:
            metrics = ['cosine', 'euclidean']
        else:
            metrics = [args.metric]

        for metric in metrics:
            if metric == 'cosine':
                similarity = cosine_similarity([emb1], [emb2])[0][0]
                print(f"Cosine similarity: {similarity:.4f}")
            elif metric == 'euclidean':
                distance = euclidean_distances([emb1], [emb2])[0][0]
                similarity = 1 / (1 + distance)
                print(f"Euclidean distance: {distance:.4f} (similarity: {similarity:.4f})")

    elif args.file:
        # Analysis of sequences from file
        print(f"Loading sequences from {args.file}...")
        sequences, labels = load_sequences_from_file(args.file)
        print(f"Loaded {len(sequences)} sequences")

        print("Extracting embeddings...")
        embeddings = []
        for i, sequence in enumerate(sequences):
            embedding = extract_embedding(sequence, model, tokenizer)
            embeddings.append(embedding)
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(sequences)} sequences")

        embeddings = np.array(embeddings)
        print(f"Embeddings shape: {embeddings.shape}")

        # Compute pairwise similarity matrix
        print(f"Computing pairwise {args.metric} similarity...")
        similarity_matrix = compute_pairwise_similarity(embeddings, args.metric)

        # Save similarity matrix
        similarity_file = os.path.join(args.output_dir, f'{args.metric}_similarity_matrix.npy')
        np.save(similarity_file, similarity_matrix)
        print(f"Similarity matrix saved to {similarity_file}")

        # Find most similar sequences for first sequence as example
        if len(sequences) > 1:
            print(f"\nMost similar sequences to sequence 0:")
            print(f"Target: {sequences[0][:50]}...")
            similar_sequences = find_most_similar(
                embeddings, sequences, 0, args.metric, args.top_k
            )

            for i, (idx, sim, seq) in enumerate(similar_sequences):
                print(f"  {i+1}. Index {idx}, Similarity: {sim:.4f}, Sequence: {seq[:50]}...")

        # Perform clustering
        print(f"\nPerforming K-means clustering with {args.clusters} clusters...")
        cluster_labels, kmeans = perform_clustering(embeddings, sequences, args.clusters)

        # Save clustering results
        results_df = pd.DataFrame({
            'sequence': sequences,
            'cluster': cluster_labels,
        })
        if labels:
            results_df['true_label'] = labels

        results_file = os.path.join(args.output_dir, 'clustering_results.csv')
        results_df.to_csv(results_file, index=False)
        print(f"Clustering results saved to {results_file}")

        # Print cluster statistics
        for cluster in range(args.clusters):
            count = np.sum(cluster_labels == cluster)
            print(f"Cluster {cluster}: {count} sequences")

        # Visualization
        if args.visualize:
            print("Creating visualization...")
            plot_file = os.path.join(args.output_dir, 'embedding_visualization.png')
            visualize_embeddings(embeddings, labels, cluster_labels, plot_file)

    else:
        print("Error: Must provide either --file or both --seq1 and --seq2")

if __name__ == "__main__":
    main()
