# Step 6: MCP Tools Documentation

## Server Information
- **Server Name**: DNABERT_2
- **Version**: 1.0.0
- **Created Date**: 2025-12-24
- **Server Path**: `src/server.py`
- **Language**: Python 3.8+
- **Framework**: FastMCP
- **Dependencies**: fastmcp, loguru, transformers, torch, sklearn, numpy, pandas

## Overview

This MCP server provides comprehensive tools for DNA sequence analysis using DNABERT-2. It implements both synchronous (immediate) and asynchronous (submit/background) APIs to handle operations of varying complexity and duration.

## Job Management Tools

| Tool | Description | Parameters | Returns |
|------|-------------|------------|---------|
| `get_job_status` | Check job progress | job_id (str) | Status, timestamps, errors |
| `get_job_result` | Get completed job results | job_id (str) | Results data or error |
| `get_job_log` | View job execution logs | job_id (str), tail (int=50) | Log lines and count |
| `cancel_job` | Cancel running job | job_id (str) | Success/error message |
| `list_jobs` | List all jobs | status (str, optional) | List of jobs with metadata |

### Job Workflow Example
```
1. Submit: submit_dna_embeddings(input_file="data.csv")
   → Returns: {"job_id": "abc123", "status": "submitted"}

2. Monitor: get_job_status(job_id="abc123")
   → Returns: {"status": "running", "started_at": "2025-12-24T10:30:00"}

3. Retrieve: get_job_result(job_id="abc123")
   → Returns: {"status": "success", "output_files": {"embeddings": "path/to/embeddings.npy"}}
```

## Synchronous Tools (Fast Operations < 10 min)

### DNA Embedding Extraction

| Tool | Description | Source Script | Est. Runtime |
|------|-------------|---------------|--------------|
| `extract_dna_embeddings` | Extract DNABERT embeddings (basic) | `scripts/extract_dna_embeddings.py` | 30 sec - 5 min |
| `extract_dna_embeddings_v2` | Extract embeddings (enhanced) | `scripts/extract_dna_embeddings.py` | 30 sec - 5 min |

#### extract_dna_embeddings
- **Description**: Extract DNA sequence embeddings using DNABERT-2 for small datasets
- **Source Script**: `scripts/extract_dna_embeddings.py`
- **Estimated Runtime**: 30 seconds - 5 minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to TSV file with 'sequence' column |
| output_file | str | No | None | Output directory to save results |
| batch_size | int | No | 32 | Batch size for processing |
| pooling | str | No | "cls" | Pooling strategy ("cls", "mean", "max") |
| kmer | int | No | 6 | K-mer size for DNABERT (3, 4, 5, or 6) |
| max_seq_length | int | No | 100 | Maximum sequence length to process |
| device | str | No | "auto" | Device to use ("auto", "cuda", "cpu") |

**Example:**
```
Use extract_dna_embeddings with input_file "examples/data/ft/6/dev.tsv"
```

#### extract_dna_embeddings_v2
- **Description**: Enhanced embedding extraction with memory estimation and validation
- **Additional Features**: Memory estimation, sequence validation, better error handling

**Additional Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| estimate_memory | bool | No | False | Only estimate memory usage without processing |
| validate_sequences | bool | No | True | Validate DNA sequences before processing |

### Sequence Similarity Analysis

#### analyze_sequence_similarity
- **Description**: Analyze similarity between DNA sequences using DNABERT-2 embeddings
- **Source Script**: `scripts/analyze_sequence_similarity.py`
- **Estimated Runtime**: 2-10 minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | No | None | Path to CSV file with 'sequence' column |
| seq1 | str | No | None | First sequence for pairwise comparison |
| seq2 | str | No | None | Second sequence for pairwise comparison |
| output_dir | str | No | None | Path to save results |
| metric | str | No | "cosine" | Similarity metric ("cosine", "euclidean") |
| pooling | str | No | "mean" | Pooling strategy ("mean", "max") |
| clusters | int | No | 2 | Number of clusters for K-means |
| visualize | bool | No | False | Create PCA visualization |

**Example:**
```
# File analysis
Use analyze_sequence_similarity with input_file "data.csv", metric "cosine", clusters 3, visualize True

# Pairwise comparison
Use analyze_sequence_similarity with seq1 "ACGTTAGC", seq2 "ACGTTCGC", metric "cosine"
```

### DNA Sequence Prediction

#### predict_dna_sequences
- **Description**: Make predictions on DNA sequences using DNABERT-2
- **Source Script**: `scripts/predict_dna_sequences.py`
- **Estimated Runtime**: 30 seconds - 5 minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | No | None | Path to CSV file with 'sequence' column |
| sequence | str | No | None | Single DNA sequence string |
| model_path | str | No | None | Path to fine-tuned model directory |
| output_file | str | No | None | Path to save predictions as CSV |
| device | str | No | "auto" | Device to use ("auto", "cuda", "cpu") |
| max_length | int | No | 512 | Maximum sequence length for tokenization |

**Example:**
```
# Single sequence prediction
Use predict_dna_sequences with sequence "ACGTTAGCTT...", model_path "models/my_model"

# Batch prediction
Use predict_dna_sequences with input_file "test_data.csv", output_file "predictions.csv"
```

### DNA Sequence Classification

#### classify_dna_sequences
- **Description**: Fine-tune DNABERT-2 for DNA sequence classification (redirects to submit API)
- **Source Script**: `scripts/classify_dna_sequences.py`
- **Note**: This operation typically takes >10 minutes, so it automatically redirects to `submit_dna_classification`

---

## Submit Tools (Long Operations > 10 min)

### Core Submit Tools

| Tool | Description | Source Script | Est. Runtime | Batch Support |
|------|-------------|---------------|--------------|---------------|
| `submit_dna_embeddings` | Large-scale embedding extraction | `scripts/extract_dna_embeddings.py` | >10 min | ✅ Yes |
| `submit_dna_embeddings_v2` | Enhanced embedding extraction | `scripts/extract_dna_embeddings.py` | >10 min | ✅ Yes |
| `submit_sequence_similarity` | Large sequence similarity analysis | `scripts/analyze_sequence_similarity.py` | >10 min | ✅ Yes |
| `submit_dna_prediction` | Large-scale prediction | `scripts/predict_dna_sequences.py` | >10 min | ✅ Yes |
| `submit_dna_classification` | Model training | `scripts/classify_dna_sequences.py` | 10-60 min | ✅ Yes |

### Planned Submit Tools (Future Development)

| Tool | Description | Status | Est. Runtime |
|------|-------------|---------|--------------|
| `submit_dna_generation` | DNA sequence generation with Evo2 | Planned | >10 min |
| `submit_variant_effect_prediction` | Variant pathogenicity prediction | Planned | >10 min |
| `submit_sequence_scoring` | Large-scale sequence scoring | Planned | >10 min |
| `submit_phage_genome_design` | Novel phage genome design | Planned | >10 min |
| `submit_batch_dna_generation` | Batch DNA generation | Planned | >10 min |
| `submit_batch_sequence_analysis` | Comprehensive batch analysis | Planned | >10 min |
| `submit_batch_dna_embeddings` | Batch embedding extraction | Planned | >10 min |

### Submit Tool Details

#### submit_dna_embeddings
- **Description**: Submit DNA embedding extraction for background processing (large datasets)
- **Suitable for**: Thousands of sequences or datasets taking >10 minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to TSV file with DNA sequences |
| batch_size | int | No | 32 | Batch size for processing |
| pooling | str | No | "cls" | Pooling strategy |
| kmer | int | No | 6 | K-mer size |
| max_seq_length | int | No | 100 | Maximum sequence length |
| device | str | No | "auto" | Device to use |
| output_dir | str | No | None | Directory to save outputs |
| job_name | str | No | None | Optional name for the job |

#### submit_dna_classification
- **Description**: Submit DNA sequence classification training for background processing
- **Suitable for**: Training DNABERT-2 models (typically 10-60+ minutes)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_dir | str | Yes | - | Directory with train.csv, dev.csv, test.csv |
| output_dir | str | No | None | Path to save model and results |
| epochs | int | No | 3 | Number of training epochs |
| max_length | int | No | 100 | Maximum sequence length |
| use_lora | bool | No | False | Use LoRA for efficient fine-tuning |
| batch_size_train | int | No | 8 | Training batch size |
| batch_size_eval | int | No | 16 | Evaluation batch size |
| learning_rate | float | No | 2e-5 | Learning rate |
| job_name | str | No | None | Optional name for the job |

**Example:**
```
Submit DNA classification training for dataset in "data/classification/"
```

#### submit_sequence_similarity
- **Description**: Submit sequence similarity analysis for background processing
- **Suitable for**: Large datasets with hundreds of sequences

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to CSV file with DNA sequences |
| output_dir | str | No | None | Directory to save outputs |
| metric | str | No | "cosine" | Similarity metric ("cosine", "euclidean") |
| pooling | str | No | "mean" | Pooling strategy ("mean", "max") |
| clusters | int | No | 2 | Number of clusters for K-means |
| visualize | bool | No | False | Create PCA visualization |
| job_name | str | No | None | Optional name for the job |

#### submit_dna_prediction
- **Description**: Submit DNA sequence prediction for background processing
- **Suitable for**: Large datasets with thousands of sequences

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to CSV file with DNA sequences |
| model_path | str | No | None | Path to fine-tuned model directory |
| output_file | str | No | None | Path to save predictions as CSV |
| device | str | No | "auto" | Device to use for computation |
| max_length | int | No | 512 | Maximum sequence length for tokenization |
| job_name | str | No | None | Optional name for the job |

---

## Workflow Examples

### Quick Analysis (Sync)
```
1. Use extract_dna_embeddings with input_file "small_dataset.tsv"
   → Returns results immediately with embeddings and metadata

2. Use analyze_sequence_similarity with input_file "small_dataset.tsv", visualize True
   → Returns similarity matrix and PCA plot
```

### Long-Running Task (Submit API)
```
1. Submit: Use submit_dna_classification with input_dir "data/classification/", epochs 5
   → Returns: {"job_id": "abc123", "status": "submitted"}

2. Monitor: Use get_job_status with job_id "abc123"
   → Returns: {"status": "running", "started_at": "2025-12-24T10:30:00"}

3. Check logs: Use get_job_log with job_id "abc123", tail 20
   → Returns: {"log_lines": ["Epoch 1/5...", "Training accuracy: 0.85"], "total_lines": 1250}

4. Get results: Use get_job_result with job_id "abc123"
   → Returns: {"status": "success", "output_files": {"model": "jobs/abc123/", "results": "jobs/abc123/test_results.txt"}}
```

### Batch Processing
```
1. Submit: Use submit_batch_dna_embeddings with input_files ["file1.tsv", "file2.tsv", "file3.tsv"]
   → Processes all files in a single job

2. Monitor: Use list_jobs with status "running"
   → See all currently running jobs

3. Results: Use get_job_result with job_id from step 1
   → Get embeddings for all input files
```

---

## File Structure

```
src/
├── server.py              # Main MCP server with all tools
├── jobs/
│   ├── __init__.py        # Job management exports
│   ├── manager.py         # Job queue and execution management
│   └── store.py           # Job status definitions
└── tools/                 # (Reserved for future tool modules)

tests/
└── test_server.py         # Server functionality tests

jobs/                      # Runtime job directory
└── {job_id}/             # Individual job directories
    ├── metadata.json     # Job metadata and status
    ├── job.log          # Execution logs
    └── output.*         # Job output files
```

---

## Error Handling

All tools return structured responses with consistent error handling:

### Success Response
```json
{
  "status": "success",
  "data": { ... },
  "metadata": { ... }
}
```

### Error Response
```json
{
  "status": "error",
  "error": "Description of what went wrong"
}
```

### Common Error Types
- **FileNotFoundError**: Input file does not exist
- **ValueError**: Invalid parameters or input format
- **ImportError**: Missing dependencies (e.g., PEFT for LoRA)
- **RuntimeError**: Model loading or execution errors
- **MemoryError**: Insufficient memory for large datasets

---

## Performance Guidelines

### When to Use Sync vs Submit APIs

**Use Sync APIs when:**
- Dataset has <100 sequences
- Expected runtime <10 minutes
- Need immediate results
- Interactive exploration

**Use Submit APIs when:**
- Dataset has >100 sequences
- Expected runtime >10 minutes
- Training models (classification)
- Batch processing multiple files
- Large-scale analysis

### Memory Considerations

- **Small datasets**: <1,000 sequences → Use sync APIs
- **Medium datasets**: 1,000-10,000 sequences → Use submit APIs with monitoring
- **Large datasets**: >10,000 sequences → Use submit APIs with batch processing

### Device Recommendations

- **CPU only**: Works but slower, use smaller batch sizes
- **GPU (CUDA)**: Recommended for faster processing
- **Multiple GPUs**: Not yet supported (future enhancement)

---

## Dependencies and Installation

### Required Python Packages
```bash
pip install fastmcp loguru transformers torch scikit-learn numpy pandas matplotlib seaborn
```

### Optional Packages
```bash
# For LoRA fine-tuning
pip install peft

# For enhanced visualization
pip install plotly
```

### Model Requirements
- DNABERT-2 model will be downloaded automatically from Hugging Face
- Requires ~500MB storage for base model
- Fine-tuned models require additional storage

---

## Future Enhancements

### Planned Features
1. **Evo2 Integration**: DNA sequence generation capabilities
2. **Variant Effect Prediction**: Pathogenicity scoring for genetic variants
3. **Enhanced Batch Processing**: Parallel processing of multiple files
4. **Model Registry**: Management of fine-tuned models
5. **Advanced Visualizations**: Interactive plots and dashboards
6. **Performance Monitoring**: Detailed job metrics and profiling
7. **Multi-GPU Support**: Distributed processing for large datasets

### API Extensions
1. **WebSocket Support**: Real-time job progress updates
2. **REST API**: HTTP endpoints for non-MCP clients
3. **Configuration Management**: User preferences and defaults
4. **Result Caching**: Avoid recomputing identical analyses
5. **Data Validation**: Enhanced input validation and suggestions

---

## Support and Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch_size parameter
   - Use CPU device instead of auto/cuda
   - Process data in smaller chunks

2. **Model Loading Errors**
   - Check internet connection (model downloads from Hugging Face)
   - Verify disk space for model cache
   - Try clearing transformers cache

3. **Job Stuck in "Running" Status**
   - Check job logs with get_job_log
   - Look for Python errors in logs
   - Cancel and restart with different parameters

4. **Import Errors**
   - Verify all dependencies installed
   - Check Python environment activation
   - Install optional dependencies for specific features

### Getting Help

- Check job logs for detailed error messages
- Use get_job_status for current job state
- Test with smaller datasets first
- Refer to source scripts for parameter details

---

## License and Attribution

This MCP server is built on:
- **DNABERT-2**: DNA sequence analysis model
- **FastMCP**: Model Context Protocol framework
- **Transformers**: Hugging Face transformer library
- **PyTorch**: Deep learning framework

Source scripts adapted from original DNABERT-2 use cases with dependency management and MCP integration.