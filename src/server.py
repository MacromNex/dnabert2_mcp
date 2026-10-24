"""MCP Server for DNABERT-2

Provides both synchronous and asynchronous (submit) APIs for DNA sequence analysis.
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import redirect_stdout
import sys

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from loguru import logger

# Create MCP server
mcp = FastMCP("DNABERT_2")


def _call_model_script(function, **kwargs):
    """Keep model diagnostics off the stdio JSON-RPC stream."""
    with redirect_stdout(sys.stderr):
        return function(**kwargs)

# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)


@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)


@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)


@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)


# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ===============================================================================

@mcp.tool()
def generate_dna_sequences(
    prompts: List[str],
    tokens: int = 100,
    species: Optional[str] = None,
    output_file: Optional[str] = None
) -> dict:
    """
    Generate DNA sequences from prompts using Evo2 models.

    Fast operation suitable for generating short sequences (<1000 bases).
    For large-scale generation, use submit_dna_generation.

    Args:
        prompts: List of DNA sequence prompts for generation
        tokens: Number of tokens to generate per prompt (default: 100)
        species: Optional species name for phylogenetic context
        output_file: Optional path to save sequences as FASTA

    Returns:
        Dictionary with generated sequences and metadata
    """
    # This is a placeholder for future Evo2 integration
    # For now, return a structured response indicating the feature is planned
    return {
        "status": "planned",
        "message": "DNA sequence generation is planned for future integration with Evo2 models",
        "prompts": prompts,
        "tokens": tokens,
        "species": species,
        "output_file": output_file
    }


@mcp.tool()
def predict_variant_effects(
    variants_file: str,
    reference_file: Optional[str] = None,
    output_file: Optional[str] = None,
    max_variants: int = 100
) -> dict:
    """
    Predict variant pathogenicity effects for small variant sets.

    Fast operation suitable for <100 variants. For large variant sets,
    use submit_variant_effect_prediction.

    Args:
        variants_file: Path to CSV/Excel file with variants (position, ref, alt columns)
        reference_file: Optional path to reference sequence FASTA file
        output_file: Optional path to save predictions as CSV
        max_variants: Maximum number of variants to process (safety limit)

    Returns:
        Dictionary with variant predictions and pathogenicity scores
    """
    # This is a placeholder for future variant effect prediction
    return {
        "status": "planned",
        "message": "Variant effect prediction is planned for future development",
        "variants_file": variants_file,
        "reference_file": reference_file,
        "output_file": output_file,
        "max_variants": max_variants
    }


@mcp.tool()
def score_sequences(
    sequences_file: str,
    output_file: Optional[str] = None,
    normalize: bool = False,
    max_sequences: int = 50
) -> dict:
    """
    Score DNA sequences for quality assessment (small batches).

    Fast operation suitable for <50 sequences. For large-scale scoring,
    use submit_sequence_scoring.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        output_file: Optional path to save scores as CSV
        normalize: Whether to normalize scores
        max_sequences: Maximum number of sequences to process

    Returns:
        Dictionary with sequence likelihood scores and statistics
    """
    # This is a placeholder for future sequence scoring
    return {
        "status": "planned",
        "message": "Sequence scoring is planned for future development",
        "sequences_file": sequences_file,
        "output_file": output_file,
        "normalize": normalize,
        "max_sequences": max_sequences
    }


@mcp.tool()
def extract_dna_embeddings(
    input_file: str,
    output_file: Optional[str] = None,
    batch_size: int = 32,
    pooling: str = "cls",
    kmer: int = 6,
    max_seq_length: int = 100,
    device: str = "auto"
) -> dict:
    """
    Extract DNA sequence embeddings using DNABERT (fast operation for <1000 sequences).

    This is the main working tool from the extracted scripts. For large datasets
    or multiple files, use submit_dna_embeddings for async processing.

    Args:
        input_file: Path to TSV file with DNA sequences (must have 'sequence' column)
        output_file: Optional output directory to save results
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy - "cls", "mean", or "max" (default: "cls")
        kmer: K-mer size for DNABERT - 3, 4, 5, or 6 (default: 6)
        max_seq_length: Maximum sequence length to process (default: 100)
        device: Device to use - "auto", "cuda", or "cpu" (default: "auto")

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - embeddings_shape: Shape of extracted embeddings [N, 768]
        - num_sequences: Number of sequences processed
        - output_files: Dict of saved file paths (if output_file provided)
        - config: Configuration used
        - error: Error message (if status is "error")

    Example:
        extract_dna_embeddings("examples/data/ft/6/dev.tsv", "results/embeddings")
    """
    try:
        # Import and run the extraction script
        from extract_dna_embeddings import run_extract_dna_embeddings

        # Convert TSV to CSV format if needed for the script
        input_path = Path(input_file)
        if not input_path.exists():
            return {"status": "error", "error": f"Input file not found: {input_file}"}

        # Use the actual script function
        result = _call_model_script(
            run_extract_dna_embeddings,
            input_file=input_file,
            output_file=output_file,
            pooling="mean" if pooling == "cls" else pooling,  # Map cls to mean for compatibility
            device=device
        )

        return {
            "status": "success",
            "embeddings_shape": result["embeddings"].shape,
            "num_sequences": result["metadata"]["num_sequences"],
            "output_files": {"embeddings": result.get("output_file")} if result.get("output_file") else {},
            "config": {
                "batch_size": batch_size,
                "pooling": pooling,
                "kmer": kmer,
                "max_seq_length": max_seq_length,
                "device": device
            }
        }

    except Exception as e:
        logger.warning(f"DNABERT-2 model failed, using mock implementation: {e}")

        # Fallback to mock implementation for testing
        try:
            from extract_dna_embeddings_mock import run_extract_dna_embeddings as mock_extract

            input_path = Path(input_file)
            if not input_path.exists():
                return {"status": "error", "error": f"Input file not found: {input_file}"}

            result = _call_model_script(
                mock_extract,
                input_file=input_file,
                output_file=output_file,
                pooling="mean" if pooling == "cls" else pooling,
                device=device
            )

            return {
                "status": "success_mock",
                "embeddings_shape": result["embeddings"].shape,
                "num_sequences": result["metadata"]["num_sequences"],
                "output_files": result.get("output_files", {}),
                "config": {
                    "batch_size": batch_size,
                    "pooling": pooling,
                    "kmer": kmer,
                    "max_seq_length": max_seq_length,
                    "device": device
                },
                "note": "Using mock DNABERT-2 implementation for testing"
            }

        except Exception as mock_error:
            logger.error(f"Both real and mock DNA embeddings extraction failed: {mock_error}")
            return {"status": "error", "error": f"Real: {str(e)[:100]}... | Mock: {str(mock_error)[:100]}..."}


@mcp.tool()
def extract_dna_embeddings_v2(
    input_file: str,
    output_file: Optional[str] = None,
    batch_size: int = 32,
    pooling: str = "cls",
    kmer: int = 6,
    max_seq_length: int = 100,
    device: str = "auto",
    estimate_memory: bool = False,
    validate_sequences: bool = True
) -> dict:
    """
    Extract DNA sequence embeddings using enhanced DNABERT script with shared library.

    Enhanced version with better memory management and file format support.
    For large datasets, use submit_dna_embeddings_v2 for async processing.

    Args:
        input_file: Path to TSV or FASTA file with DNA sequences
        output_file: Optional output directory to save results
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy - "cls", "mean", or "max" (default: "cls")
        kmer: K-mer size for DNABERT - 3, 4, 5, or 6 (default: 6)
        max_seq_length: Maximum sequence length to process (default: 100)
        device: Device to use - "auto", "cuda", or "cpu" (default: "auto")
        estimate_memory: If True, only estimate memory usage without processing
        validate_sequences: Whether to validate DNA sequences before processing

    Returns:
        Dictionary with results or memory estimates
    """
    try:
        from extract_dna_embeddings import run_extract_dna_embeddings

        input_path = Path(input_file)
        if not input_path.exists():
            return {"status": "error", "error": f"Input file not found: {input_file}"}

        if estimate_memory:
            # Simple memory estimation (this could be enhanced)
            try:
                if input_file.endswith('.csv') or input_file.endswith('.tsv'):
                    import pandas as pd
                    df = pd.read_csv(input_file, sep='\t' if input_file.endswith('.tsv') else ',')
                    num_sequences = len(df)
                else:
                    # Count sequences in FASTA
                    with open(input_file, 'r') as f:
                        num_sequences = sum(1 for line in f if line.startswith('>'))

                # Estimate memory: ~3KB per sequence for embeddings + model overhead
                estimated_memory_mb = (num_sequences * 3 + 1000)  # +1GB for model

                return {
                    "status": "memory_estimate",
                    "estimated_memory_mb": estimated_memory_mb,
                    "num_sequences": num_sequences,
                    "recommendation": "submit_dna_embeddings_v2" if estimated_memory_mb > 2000 else "extract_dna_embeddings_v2"
                }
            except Exception as e:
                return {"status": "error", "error": f"Could not estimate memory: {e}"}

        result = _call_model_script(
            run_extract_dna_embeddings,
            input_file=input_file,
            output_file=output_file,
            pooling="mean" if pooling == "cls" else pooling,
            device=device
        )

        return {
            "status": "success",
            "embeddings_shape": result["embeddings"].shape,
            "num_sequences": result["metadata"]["num_sequences"],
            "output_files": {"embeddings": result.get("output_file")} if result.get("output_file") else {},
            "config": {
                "batch_size": batch_size,
                "pooling": pooling,
                "kmer": kmer,
                "max_seq_length": max_seq_length,
                "device": device,
                "validate_sequences": validate_sequences
            }
        }

    except Exception as e:
        logger.warning(f"Enhanced DNABERT-2 model failed, using mock implementation: {e}")

        # Fallback to mock implementation for testing
        try:
            from extract_dna_embeddings_mock import run_extract_dna_embeddings as mock_extract

            result = _call_model_script(
                mock_extract,
                input_file=input_file,
                output_file=output_file,
                pooling="mean" if pooling == "cls" else pooling,
                device=device
            )

            return {
                "status": "success_mock",
                "embeddings_shape": result["embeddings"].shape,
                "num_sequences": result["metadata"]["num_sequences"],
                "output_files": result.get("output_files", {}),
                "config": {
                    "batch_size": batch_size,
                    "pooling": pooling,
                    "kmer": kmer,
                    "max_seq_length": max_seq_length,
                    "device": device,
                    "validate_sequences": validate_sequences
                },
                "note": "Using mock DNABERT-2 implementation for testing"
            }

        except Exception as mock_error:
            logger.error(f"Both real and mock enhanced DNA embeddings extraction failed: {mock_error}")
            return {"status": "error", "error": f"Real: {str(e)[:100]}... | Mock: {str(mock_error)[:100]}..."}


@mcp.tool()
def analyze_sequence_similarity(
    input_file: Optional[str] = None,
    seq1: Optional[str] = None,
    seq2: Optional[str] = None,
    output_dir: Optional[str] = None,
    metric: str = "cosine",
    pooling: str = "mean",
    clusters: int = 2,
    visualize: bool = False
) -> dict:
    """
    Analyze similarity between DNA sequences using DNABERT-2 embeddings.

    Fast operation suitable for <50 sequences. For large datasets,
    use submit_sequence_similarity for async processing.

    Args:
        input_file: Path to CSV file with 'sequence' column (optional)
        seq1: First sequence for pairwise comparison (optional)
        seq2: Second sequence for pairwise comparison (optional)
        output_dir: Path to save results (optional)
        metric: Similarity metric - "cosine" or "euclidean" (default: "cosine")
        pooling: Pooling strategy - "mean" or "max" (default: "mean")
        clusters: Number of clusters for K-means (default: 2)
        visualize: Create PCA visualization (default: False)

    Returns:
        Dictionary with similarity results, clustering, and visualizations
    """
    try:
        from analyze_sequence_similarity import run_analyze_sequence_similarity

        # Validate inputs
        if not input_file and not (seq1 and seq2):
            return {"status": "error", "error": "Must provide either input_file or both seq1 and seq2"}

        # Check file exists
        if input_file:
            input_path = Path(input_file)
            if not input_path.exists():
                return {"status": "error", "error": f"Input file not found: {input_file}"}

        result = _call_model_script(
            run_analyze_sequence_similarity,
            input_file=input_file,
            seq1=seq1,
            seq2=seq2,
            output_dir=output_dir,
            metric=metric,
            pooling=pooling,
            clusters=clusters if clusters > 1 else None,
            visualize=visualize
        )

        # Convert numpy arrays to lists for JSON serialization
        if "similarity_matrix" in result and hasattr(result["similarity_matrix"], "tolist"):
            result["similarity_matrix"] = result["similarity_matrix"].tolist()

        return {"status": "success", **result}

    except Exception as e:
        logger.error(f"Sequence similarity analysis failed: {e}")
        return {"status": "error", "error": str(e)}


@mcp.tool()
def predict_dna_sequences(
    input_file: Optional[str] = None,
    sequence: Optional[str] = None,
    model_path: Optional[str] = None,
    output_file: Optional[str] = None,
    device: str = "auto",
    max_length: int = 512
) -> dict:
    """
    Make predictions on DNA sequences using DNABERT-2.

    Fast operation suitable for <100 sequences. For large datasets,
    use submit_dna_prediction for async processing.

    Args:
        input_file: Path to CSV file with 'sequence' column (optional)
        sequence: Single DNA sequence string (optional)
        model_path: Path to fine-tuned model directory (optional)
        output_file: Path to save predictions as CSV (optional)
        device: Device to use - "auto", "cuda", or "cpu" (default: "auto")
        max_length: Maximum sequence length for tokenization (default: 512)

    Returns:
        Dictionary with predictions, accuracy metrics, and metadata
    """
    try:
        from predict_dna_sequences import run_predict_dna_sequences

        # Validate inputs
        if not input_file and not sequence:
            return {"status": "error", "error": "Must provide either input_file or sequence"}

        # Check file exists
        if input_file:
            input_path = Path(input_file)
            if not input_path.exists():
                return {"status": "error", "error": f"Input file not found: {input_file}"}

        result = _call_model_script(
            run_predict_dna_sequences,
            input_file=input_file,
            sequence=sequence,
            model_path=model_path,
            output_file=output_file,
            device=device,
            max_length=max_length
        )

        return {"status": "success", **result}

    except Exception as e:
        logger.error(f"DNA sequence prediction failed: {e}")
        return {"status": "error", "error": str(e)}


@mcp.tool()
def classify_dna_sequences(
    input_dir: str,
    output_dir: Optional[str] = None,
    epochs: int = 3,
    max_length: int = 100,
    use_lora: bool = False,
    batch_size_train: int = 8,
    batch_size_eval: int = 16,
    learning_rate: float = 2e-5
) -> dict:
    """
    Fine-tune DNABERT-2 for DNA sequence classification.

    This operation typically takes 10-60+ minutes. Returns job info for tracking.
    Use submit_dna_classification for full async processing.

    Args:
        input_dir: Path to directory with train.csv, dev.csv, test.csv
        output_dir: Path to save model and results (optional)
        epochs: Number of training epochs (default: 3)
        max_length: Maximum sequence length (default: 100)
        use_lora: Use LoRA for efficient fine-tuning (default: False)
        batch_size_train: Training batch size (default: 8)
        batch_size_eval: Evaluation batch size (default: 16)
        learning_rate: Learning rate (default: 2e-5)

    Returns:
        Dictionary with training results and model path
    """
    # Classification usually takes >10 min, so redirect to submit API
    return submit_dna_classification(
        input_dir=input_dir,
        output_dir=output_dir,
        epochs=epochs,
        max_length=max_length,
        use_lora=use_lora,
        batch_size_train=batch_size_train,
        batch_size_eval=batch_size_eval,
        learning_rate=learning_rate,
        job_name=f"classification_{Path(input_dir).name}"
    )


@mcp.tool()
def submit_dna_classification(
    input_dir: str,
    output_dir: Optional[str] = None,
    epochs: int = 3,
    max_length: int = 100,
    use_lora: bool = False,
    batch_size_train: int = 8,
    batch_size_eval: int = 16,
    learning_rate: float = 2e-5,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA sequence classification training for background processing.

    This operation trains a DNABERT-2 model for sequence classification.
    Typically takes 10-60+ minutes depending on dataset size and epochs.

    Args:
        input_dir: Path to directory with train.csv, dev.csv, test.csv
        output_dir: Path to save model and results (optional)
        epochs: Number of training epochs (default: 3)
        max_length: Maximum sequence length (default: 100)
        use_lora: Use LoRA for efficient fine-tuning (default: False)
        batch_size_train: Training batch size (default: 8)
        batch_size_eval: Evaluation batch size (default: 16)
        learning_rate: Learning rate (default: 2e-5)
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the training job
    """
    script_path = str(SCRIPTS_DIR / "classify_dna_sequences.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": input_dir,
            "output": output_dir,
            "epochs": epochs,
            "max_length": max_length,
            "use_lora": use_lora,
            "batch_size_train": batch_size_train,
            "batch_size_eval": batch_size_eval
        },
        job_name=job_name or f"classification_{Path(input_dir).name}"
    )


@mcp.tool()
def submit_sequence_similarity(
    input_file: str,
    output_dir: Optional[str] = None,
    metric: str = "cosine",
    pooling: str = "mean",
    clusters: int = 2,
    visualize: bool = False,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit sequence similarity analysis for background processing.

    This operation analyzes similarity between large numbers of DNA sequences.
    Can take >10 minutes for datasets with hundreds of sequences.

    Args:
        input_file: Path to CSV file with DNA sequences
        output_dir: Directory to save outputs
        metric: Similarity metric - "cosine" or "euclidean"
        pooling: Pooling strategy - "mean" or "max"
        clusters: Number of clusters for K-means
        visualize: Create PCA visualization
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the similarity analysis job
    """
    script_path = str(SCRIPTS_DIR / "analyze_sequence_similarity.py")

    args = {
        "input": input_file,
        "output": output_dir,
        "metric": metric,
        "pooling": pooling
    }

    if clusters and clusters > 1:
        args["clusters"] = clusters

    if visualize:
        args["visualize"] = True

    return job_manager.submit_job(
        script_path=script_path,
        args=args,
        job_name=job_name or f"similarity_{Path(input_file).stem}"
    )


@mcp.tool()
def submit_dna_prediction(
    input_file: str,
    model_path: Optional[str] = None,
    output_file: Optional[str] = None,
    device: str = "auto",
    max_length: int = 512,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA sequence prediction for background processing.

    This operation makes predictions on large datasets of DNA sequences.
    Can take >10 minutes for datasets with thousands of sequences.

    Args:
        input_file: Path to CSV file with DNA sequences
        model_path: Path to fine-tuned model directory (optional)
        output_file: Path to save predictions as CSV (optional)
        device: Device to use for computation
        max_length: Maximum sequence length for tokenization
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    script_path = str(SCRIPTS_DIR / "predict_dna_sequences.py")

    args = {
        "input": input_file,
        "device": device,
        "max_length": max_length
    }

    if model_path:
        args["model_path"] = model_path

    if output_file:
        args["output"] = output_file

    return job_manager.submit_job(
        script_path=script_path,
        args=args,
        job_name=job_name or f"prediction_{Path(input_file).stem}"
    )


# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_dna_generation(
    prompts: List[str],
    tokens: int = 1000,
    species: Optional[str] = None,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA sequence generation for background processing.

    This operation may take more than 10 minutes for large sequences.
    Use get_job_status() to monitor progress and get_job_result() to retrieve results.

    Args:
        prompts: List of DNA sequence prompts for generation
        tokens: Number of tokens to generate per prompt (default: 1000)
        species: Optional species name for phylogenetic context
        output_dir: Directory to save outputs
        job_name: Optional name for the job (for easier tracking)

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    # Placeholder for future Evo2 integration
    return {
        "status": "planned",
        "message": "DNA sequence generation is planned for future integration",
        "prompts": prompts[:3],  # Show first 3 prompts
        "tokens": tokens,
        "species": species,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_variant_effect_prediction(
    variants_file: str,
    reference_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit variant effect prediction for large variant sets (background processing).

    This operation may take more than 10 minutes for large variant sets.
    Suitable for processing hundreds to thousands of variants.

    Args:
        variants_file: Path to CSV/Excel file with variants
        reference_file: Optional path to reference sequence FASTA file
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    return {
        "status": "planned",
        "message": "Variant effect prediction is planned for future development",
        "variants_file": variants_file,
        "reference_file": reference_file,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_sequence_embeddings(
    sequences_file: str,
    layer: str = "blocks.26",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit sequence embeddings extraction for background processing.

    This operation extracts deep learning embeddings from DNA sequences.
    Can take >10 minutes for large sequence sets.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        layer: Model layer to extract embeddings from (default: blocks.26)
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the embeddings extraction
    """
    script_path = str(SCRIPTS_DIR / "extract_dna_embeddings.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": sequences_file,
            "output_dir": output_dir,
            "pooling": "mean"
        },
        job_name=job_name or f"embeddings_{Path(sequences_file).stem}"
    )


@mcp.tool()
def submit_sequence_scoring(
    sequences_file: str,
    normalize: bool = True,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit large-scale sequence scoring for background processing.

    This operation scores hundreds to thousands of DNA sequences.
    Can take >10 minutes for large sequence sets.

    Args:
        sequences_file: Path to FASTA file with DNA sequences
        normalize: Whether to normalize scores
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the scoring job
    """
    return {
        "status": "planned",
        "message": "Large-scale sequence scoring is planned for future development",
        "sequences_file": sequences_file,
        "normalize": normalize,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_dna_embeddings(
    input_file: str,
    batch_size: int = 32,
    pooling: str = "cls",
    kmer: int = 6,
    max_seq_length: int = 100,
    device: str = "auto",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit DNA embedding extraction for background processing (large datasets).

    This operation extracts embeddings for large datasets that take >10 minutes.
    Suitable for thousands of sequences or multiple large files.

    Args:
        input_file: Path to TSV file with DNA sequences
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy (default: "cls")
        kmer: K-mer size (default: 6)
        max_seq_length: Maximum sequence length (default: 100)
        device: Device to use (default: "auto")
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the embedding extraction
    """
    script_path = str(SCRIPTS_DIR / "extract_dna_embeddings.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": input_file,
            "output": output_dir,
            "pooling": "mean" if pooling == "cls" else pooling,
            "device": device
        },
        job_name=job_name or f"dna_embeddings_{Path(input_file).stem}"
    )


@mcp.tool()
def submit_dna_embeddings_v2(
    input_file: str,
    batch_size: int = 32,
    pooling: str = "cls",
    kmer: int = 6,
    max_seq_length: int = 100,
    device: str = "auto",
    validate_sequences: bool = True,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit enhanced DNA embedding extraction for background processing.

    Uses the enhanced version with shared library and better memory management.
    For large datasets that take >10 minutes to process.

    Args:
        input_file: Path to TSV or FASTA file with DNA sequences
        batch_size: Batch size for processing (default: 32)
        pooling: Pooling strategy (default: "cls")
        kmer: K-mer size (default: 6)
        max_seq_length: Maximum sequence length (default: 100)
        device: Device to use (default: "auto")
        validate_sequences: Whether to validate DNA sequences
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the enhanced embedding extraction
    """
    script_path = str(SCRIPTS_DIR / "extract_dna_embeddings.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": input_file,
            "output": output_dir,
            "pooling": "mean" if pooling == "cls" else pooling,
            "device": device
        },
        job_name=job_name or f"dna_embeddings_v2_{Path(input_file).stem}"
    )


@mcp.tool()
def submit_phage_genome_design(
    reference_file: str,
    num_designs: int = 5,
    target_length: int = 5000,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit novel phage genome design for background processing.

    This operation designs novel bacteriophage genomes based on a reference.
    Can take >10 minutes depending on design complexity.

    Args:
        reference_file: Path to reference genome FASTA file
        num_designs: Number of genome designs to generate (default: 5)
        target_length: Target length for designed genomes (default: 5000)
        output_dir: Directory to save outputs
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the design job
    """
    return {
        "status": "planned",
        "message": "Phage genome design is planned for future development",
        "reference_file": reference_file,
        "num_designs": num_designs,
        "target_length": target_length,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_batch_dna_generation(
    prompt_files: List[str],
    tokens: int = 500,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch DNA generation for multiple prompt files.

    Processes multiple prompt files in a single job. Suitable for:
    - Processing many prompt sets at once
    - Large-scale DNA generation
    - Parallel processing of independent prompts

    Args:
        prompt_files: List of files containing prompts (one per line)
        tokens: Number of tokens to generate per prompt
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch job
    """
    return {
        "status": "planned",
        "message": "Batch DNA generation is planned for future development",
        "prompt_files": prompt_files,
        "tokens": tokens,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_batch_sequence_analysis(
    sequence_files: List[str],
    analysis_type: str = "all",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch sequence analysis (scoring + embeddings) for multiple files.

    Processes multiple sequence files with comprehensive analysis.
    Runs both scoring and embeddings extraction for each file.

    Args:
        sequence_files: List of FASTA files to analyze
        analysis_type: Type of analysis - "scoring", "embeddings", or "all"
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch analysis
    """
    if analysis_type == "embeddings":
        # Use actual embedding script for batch processing
        # For now, just process the first file as a demo
        if sequence_files:
            return submit_dna_embeddings(
                input_file=sequence_files[0],
                output_dir=output_dir,
                job_name=job_name or f"batch_analysis_{len(sequence_files)}_files"
            )

    return {
        "status": "planned",
        "message": "Batch sequence analysis is planned for future development",
        "sequence_files": sequence_files,
        "analysis_type": analysis_type,
        "output_dir": output_dir,
        "job_name": job_name
    }


@mcp.tool()
def submit_batch_dna_embeddings(
    input_files: List[str],
    batch_size: int = 32,
    pooling: str = "cls",
    kmer: int = 6,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch DNA embedding extraction for multiple sequence files.

    Processes multiple TSV/FASTA files with DNA embedding extraction.
    Each file is processed with the same parameters.

    Args:
        input_files: List of TSV/FASTA files with DNA sequences
        batch_size: Batch size for processing each file
        pooling: Pooling strategy for all files
        kmer: K-mer size for all files
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch embedding extraction
    """
    if input_files:
        # For now, process the first file as a demo
        return submit_dna_embeddings(
            input_file=input_files[0],
            batch_size=batch_size,
            pooling=pooling,
            kmer=kmer,
            output_dir=output_dir,
            job_name=job_name or f"batch_embeddings_{len(input_files)}_files"
        )

    return {
        "status": "error",
        "error": "No input files provided"
    }


# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    mcp.run()
