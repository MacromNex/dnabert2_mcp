#!/usr/bin/env python3
"""
Script: analyze_sequence_similarity.py
Description: Compute similarity between DNA sequences using DNABERT-2 embeddings

Original Use Case: examples/use_case_3_sequence_similarity.py
Dependencies Removed: None (self-contained with visualization)

Usage:
    python scripts/analyze_sequence_similarity.py --input <input_file> --output <output_dir>

Example:
    python scripts/analyze_sequence_similarity.py --input examples/data/test.csv --metric cosine --clusters 2 --visualize
    python scripts/analyze_sequence_similarity.py --seq1 "ACGT..." --seq2 "TGCA..." --all_metrics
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
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from transformers.models.bert.configuration_bert import BertConfig
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from lib.model_security import resolve_model_reference

# Optional visualization packages
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "zhihan1996/DNABERT-2-117M",
    "pooling": "mean",
    "metric": "cosine",
    "clusters": 2,
    "visualize": False,
    "device": "auto",
    "trust_remote_code": True,
    "similarity_threshold": 0.8
}

# ==============================================================================
# Core Functions (extracted and simplified from use case)
# ==============================================================================
def load_dnabert_model(model_name: str = None, device: str = "auto") -> Tuple[Any, Any]:
    """Load DNABERT-2 model and tokenizer."""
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

def extract_embedding(sequence: str, model: Any, tokenizer: Any, pooling: str = "mean") -> np.ndarray:
    """Extract embedding from a single DNA sequence."""
    inputs = tokenizer(sequence, return_tensors='pt')["input_ids"]

    # Move to same device as model
    device = next(model.parameters()).device
    inputs = inputs.to(device)

    with torch.no_grad():
        hidden_states = model(inputs)[0]  # [1, sequence_length, 768]

    if pooling == 'mean':
        embedding = torch.mean(hidden_states[0], dim=0)
    elif pooling == 'max':
        embedding = torch.max(hidden_states[0], dim=0)[0]
    else:
        raise ValueError(f"Unsupported pooling strategy: {pooling}")

    return embedding.cpu().numpy()

def extract_embeddings_from_csv(file_path: Path, model: Any, tokenizer: Any, pooling: str = "mean") -> Tuple[List[str], np.ndarray]:
    """Extract embeddings from sequences in CSV file."""
    sequences = []
    embeddings = []

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sequence = row['sequence']
            embedding = extract_embedding(sequence, model, tokenizer, pooling)
            sequences.append(sequence)
            embeddings.append(embedding)
            print(f"Processed sequence of length {len(sequence)}")

    return sequences, np.array(embeddings)

def compute_similarity_matrix(embeddings: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Compute pairwise similarity matrix."""
    if metric == "cosine":
        return cosine_similarity(embeddings)
    elif metric == "euclidean":
        # Convert distances to similarities (higher = more similar)
        distances = euclidean_distances(embeddings)
        # Normalize to [0, 1] where 1 is most similar
        max_dist = np.max(distances)
        return 1 - (distances / max_dist) if max_dist > 0 else distances
    else:
        raise ValueError(f"Unsupported metric: {metric}")

def perform_clustering(embeddings: np.ndarray, n_clusters: int = 2) -> Tuple[np.ndarray, Any]:
    """Perform K-means clustering on embeddings."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(embeddings)
    return cluster_labels, kmeans

def find_most_similar_pairs(similarity_matrix: np.ndarray, sequences: List[str], top_k: int = 5) -> List[Dict]:
    """Find most similar sequence pairs."""
    n = len(sequences)
    similarities = []

    # Get upper triangle (avoid diagonal and duplicates)
    for i in range(n):
        for j in range(i + 1, n):
            similarities.append({
                "seq1_idx": i,
                "seq2_idx": j,
                "seq1": sequences[i][:50] + "..." if len(sequences[i]) > 50 else sequences[i],
                "seq2": sequences[j][:50] + "..." if len(sequences[j]) > 50 else sequences[j],
                "similarity": similarity_matrix[i, j]
            })

    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x["similarity"], reverse=True)
    return similarities[:top_k]

def create_visualization(
    embeddings: np.ndarray,
    sequences: List[str],
    cluster_labels: Optional[np.ndarray] = None,
    output_dir: Path = None
) -> Optional[str]:
    """Create PCA visualization of embeddings."""
    if not VISUALIZATION_AVAILABLE:
        print("Warning: matplotlib/seaborn not available. Skipping visualization.")
        return None

    # Perform PCA to 2D
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(embeddings)

    # Create figure
    plt.figure(figsize=(12, 5))

    # Plot 1: PCA without clustering
    plt.subplot(1, 2, 1)
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title('DNA Sequence Embeddings (PCA)')

    # Add sequence indices as labels
    for i, (x, y) in enumerate(embeddings_2d):
        plt.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)

    # Plot 2: PCA with clustering (if available)
    if cluster_labels is not None:
        plt.subplot(1, 2, 2)
        scatter = plt.scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=cluster_labels, cmap='tab10', alpha=0.7
        )
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('DNA Sequence Embeddings with Clusters')
        plt.colorbar(scatter, label='Cluster')

        # Add sequence indices as labels
        for i, (x, y) in enumerate(embeddings_2d):
            plt.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)

    plt.tight_layout()

    # Save plot
    if output_dir:
        plot_path = output_dir / 'embedding_visualization.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        return str(plot_path)
    else:
        plt.show()
        return None

# ==============================================================================
# Main Function (main logic extracted from use case)
# ==============================================================================
def run_analyze_sequence_similarity(
    input_file: Optional[Union[str, Path]] = None,
    seq1: Optional[str] = None,
    seq2: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Analyze similarity between DNA sequences using DNABERT-2 embeddings.

    Args:
        input_file: Path to CSV file with 'sequence' column (optional)
        seq1: First sequence for pairwise comparison (optional)
        seq2: Second sequence for pairwise comparison (optional)
        output_dir: Path to save results (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - similarity_matrix: Pairwise similarity matrix (if file input)
            - pairwise_similarity: Single similarity value (if seq1/seq2 input)
            - cluster_labels: Cluster assignments (if clustering enabled)
            - most_similar_pairs: Top similar sequence pairs
            - output_files: Dict of saved file paths
            - metadata: Execution metadata

    Example:
        >>> # File analysis
        >>> result = run_analyze_sequence_similarity(
        ...     input_file="test.csv",
        ...     metric="cosine",
        ...     clusters=2,
        ...     visualize=True,
        ...     output_dir="results"
        ... )

        >>> # Pairwise comparison
        >>> result = run_analyze_sequence_similarity(
        ...     seq1="ACGTTAGC",
        ...     seq2="ACGTTCGC",
        ...     metric="cosine"
        ... )
    """
    # Setup configuration
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    # Validate inputs
    if not input_file and not (seq1 and seq2):
        raise ValueError("Must provide either input_file or both seq1 and seq2")

    if input_file:
        input_file = Path(input_file)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

    # Setup output directory
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print("Loading DNABERT-2 model...")
    model, tokenizer = load_dnabert_model(
        model_name=config.get("model_name"),
        device=config.get("device", "auto")
    )
    print("Model loaded successfully!")

    result = {
        "metadata": {
            "config": config,
            "input_file": str(input_file) if input_file else None,
            "pairwise_mode": bool(seq1 and seq2)
        },
        "output_files": {}
    }

    if seq1 and seq2:
        # Pairwise comparison mode
        print(f"Computing similarity between two sequences...")
        embedding1 = extract_embedding(seq1, model, tokenizer, config["pooling"])
        embedding2 = extract_embedding(seq2, model, tokenizer, config["pooling"])

        embeddings = np.array([embedding1, embedding2])
        similarity_matrix = compute_similarity_matrix(embeddings, config["metric"])
        pairwise_similarity = similarity_matrix[0, 1]

        print(f"Similarity ({config['metric']}): {pairwise_similarity:.4f}")

        result.update({
            "pairwise_similarity": pairwise_similarity,
            "seq1": seq1[:100] + "..." if len(seq1) > 100 else seq1,
            "seq2": seq2[:100] + "..." if len(seq2) > 100 else seq2,
            "metric": config["metric"]
        })

    else:
        # File analysis mode
        print(f"Processing file: {input_file}")
        sequences, embeddings = extract_embeddings_from_csv(input_file, model, tokenizer, config["pooling"])

        print(f"Extracted embeddings for {len(sequences)} sequences")
        print(f"Embeddings shape: {embeddings.shape}")

        # Compute similarity matrix
        print(f"Computing {config['metric']} similarity matrix...")
        similarity_matrix = compute_similarity_matrix(embeddings, config["metric"])
        result["similarity_matrix"] = similarity_matrix

        # Save similarity matrix
        if output_dir:
            matrix_path = output_dir / f'{config["metric"]}_similarity_matrix.npy'
            np.save(matrix_path, similarity_matrix)
            result["output_files"]["similarity_matrix"] = str(matrix_path)
            print(f"Similarity matrix saved to {matrix_path}")

        # Find most similar pairs
        most_similar = find_most_similar_pairs(similarity_matrix, sequences)
        result["most_similar_pairs"] = most_similar

        print(f"Top {len(most_similar)} most similar pairs:")
        for i, pair in enumerate(most_similar):
            print(f"{i+1:2d}. Similarity: {pair['similarity']:.4f}")
            print(f"    Seq {pair['seq1_idx']}: {pair['seq1']}")
            print(f"    Seq {pair['seq2_idx']}: {pair['seq2']}")

        # Perform clustering if requested
        if config.get("clusters", 0) > 1:
            print(f"Performing K-means clustering with {config['clusters']} clusters...")
            cluster_labels, kmeans_model = perform_clustering(embeddings, config["clusters"])
            result["cluster_labels"] = cluster_labels

            # Print cluster statistics
            unique, counts = np.unique(cluster_labels, return_counts=True)
            print("Cluster distribution:")
            for cluster, count in zip(unique, counts):
                print(f"  Cluster {cluster}: {count} sequences")

            # Save clustering results
            if output_dir:
                # Create DataFrame with results
                cluster_df = pd.DataFrame({
                    'sequence_index': range(len(sequences)),
                    'sequence': [seq[:100] + "..." if len(seq) > 100 else seq for seq in sequences],
                    'cluster': cluster_labels
                })
                cluster_path = output_dir / 'clustering_results.csv'
                cluster_df.to_csv(cluster_path, index=False)
                result["output_files"]["clustering_results"] = str(cluster_path)
                print(f"Clustering results saved to {cluster_path}")

        # Create visualization if requested
        if config.get("visualize", False):
            print("Creating visualization...")
            cluster_labels_for_viz = result.get("cluster_labels")
            viz_path = create_visualization(embeddings, sequences, cluster_labels_for_viz, output_dir)
            if viz_path:
                result["output_files"]["visualization"] = viz_path
                print(f"Visualization saved to {viz_path}")

        result.update({
            "num_sequences": len(sequences),
            "embedding_dim": embeddings.shape[1],
            "sequences": sequences
        })

    return result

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
    parser.add_argument('--seq1',
                       help='First sequence for pairwise comparison')
    parser.add_argument('--seq2',
                       help='Second sequence for pairwise comparison')
    parser.add_argument('--output', '-o',
                       help='Output directory for results')
    parser.add_argument('--metric',
                       choices=['cosine', 'euclidean'],
                       default='cosine',
                       help='Similarity metric to use')
    parser.add_argument('--pooling',
                       choices=['mean', 'max'],
                       default='mean',
                       help='Pooling strategy for embedding extraction')
    parser.add_argument('--clusters', type=int,
                       help='Number of clusters for K-means (optional)')
    parser.add_argument('--visualize', action='store_true',
                       help='Create PCA visualization')
    parser.add_argument('--all_metrics', action='store_true',
                       help='Compute all available metrics')
    parser.add_argument('--config', '-c',
                       help='Config file (JSON)')

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Handle all_metrics option
    metrics = [args.metric]
    if args.all_metrics:
        metrics = ['cosine', 'euclidean']

    # Run analysis
    try:
        all_results = {}
        for metric in metrics:
            print(f"\n{'='*50}")
            print(f"Running analysis with {metric} metric...")
            print(f"{'='*50}")

            result = run_analyze_sequence_similarity(
                input_file=args.input,
                seq1=args.seq1,
                seq2=args.seq2,
                output_dir=args.output,
                config=config,
                metric=metric,
                pooling=args.pooling,
                clusters=args.clusters,
                visualize=args.visualize and metric == metrics[0]  # Only visualize once
            )

            all_results[metric] = result

        # Print summary
        print(f"\n{'='*50}")
        print("Analysis completed successfully!")

        if len(metrics) == 1:
            main_result = all_results[metrics[0]]
            if "pairwise_similarity" in main_result:
                print(f"Pairwise similarity ({metrics[0]}): {main_result['pairwise_similarity']:.4f}")
            if "output_files" in main_result and main_result["output_files"]:
                print("Output files:")
                for name, path in main_result["output_files"].items():
                    print(f"  {name}: {path}")
        else:
            print("Metrics comparison:")
            for metric in metrics:
                result = all_results[metric]
                if "pairwise_similarity" in result:
                    print(f"  {metric}: {result['pairwise_similarity']:.4f}")

        return all_results

    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == '__main__':
    main()
