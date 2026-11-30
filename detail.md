# DNABERT_2 MCP

> Comprehensive DNA sequence analysis using DNABERT-2 with Model Context Protocol support

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Local Usage (Scripts)](#local-usage-scripts)
- [MCP Server Installation](#mcp-server-installation)
- [Using with Claude Code](#using-with-claude-code)
- [Using with Gemini CLI](#using-with-gemini-cli)
- [Available Tools](#available-tools)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Overview

This MCP server provides comprehensive tools for DNA sequence analysis using the DNABERT-2 model. It enables embedding extraction, sequence classification, similarity analysis, and prediction tasks through both synchronous (immediate) and asynchronous (background) APIs.

### Features
- **DNA Sequence Embedding Extraction**: Extract 768-dimensional embeddings using DNABERT-2
- **Sequence Classification**: Fine-tune models for binary/multi-class DNA sequence classification
- **Similarity Analysis**: Compute sequence similarity with clustering and visualization
- **Sequence Prediction**: Make predictions using trained DNABERT-2 models
- **Batch Processing**: Handle large-scale datasets with background job management
- **Deterministic Mock Utility**: Explicit contract-testing path; production tools fail closed

### Directory Structure
```
./
├── README.md               # This file
├── env/                    # Reproducible runtime (Python 3.10)
├── requirements.txt        # Pinned Python dependencies
├── src/
│   ├── server.py           # MCP server with 26 tools
│   └── jobs/               # Job management system
├── scripts/
│   ├── extract_dna_embeddings.py      # DNA embeddings extraction
│   ├── extract_dna_embeddings_mock.py # Explicit mock contract utility
│   ├── analyze_sequence_similarity.py # Sequence similarity analysis
│   ├── predict_dna_sequences.py       # DNA sequence prediction
│   ├── classify_dna_sequences.py      # Model fine-tuning
│   └── lib/                # Shared utilities
├── examples/
│   ├── data/               # Demo CSV files (train, dev, test)
│   └── models/             # Example model directory
├── configs/                # Configuration files
├── tests/                  # Regression and integration tests
```

---

## Installation

### Prerequisites
- Python 3.10, or Conda/Mamba able to create a Python 3.10 environment
- Linux x86_64 for the pinned CUDA 11.7 PyTorch wheel
- `curl` and `sha256sum`
- ~6 GB for the runtime, plus model cache space

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd dnabert2_mcp
bash quick_setup.sh
```

The script creates one Python 3.10 environment containing the MCP server,
PyTorch, Transformers, and all analysis dependencies. It downloads a pinned
CUDA 11.7 PyTorch wheel, verifies its SHA-256, installs `requirements.txt`,
and runs `pip check`.

The DNABERT-2 base model is resolved at pinned revision
`7bce263b15377fc15361f52cfab88f8b586abda0`. Every model file is checked
against `scripts/lib/model_manifest.json` before remote model code is loaded.
Fine-tuned checkpoints must live under `./models` or a directory listed in
`DNABERT2_MODEL_ROOTS`, and must include `model.safetensors`.

### Manual Installation (Alternative)

If you prefer manual installation, first create a Python 3.10 environment and
install the verified PyTorch wheel used by `quick_setup.sh`:

```bash
mamba create -p ./env python=3.10 pip -y
mamba activate ./env
curl -fL -o torch.whl \
  https://mirrors.aliyun.com/pytorch-wheels/cu117/torch-1.13.1%2Bcu117-cp310-cp310-linux_x86_64.whl
echo "14c5c9db09df8cf1b3942a3479c779da6e293a84a162d8a6ac71e2bde30e30c5  torch.whl" | sha256sum -c -
pip install torch.whl
pip install -r requirements.txt
pip check
```

---

## Local Usage (Scripts)

You can use the scripts directly without MCP for local processing.

### Available Scripts

| Script | Description | Runtime | Example |
|--------|-------------|---------|---------|
| `extract_dna_embeddings.py` | Extract DNA embeddings using DNABERT-2 | 30s - 5min | See below |
| `analyze_sequence_similarity.py` | Analyze sequence similarity with clustering | 2-10min | See below |
| `predict_dna_sequences.py` | Make predictions with trained models | 30s - 5min | See below |
| `classify_dna_sequences.py` | Fine-tune DNABERT-2 for classification | 10-60min | See below |

### Script Examples

#### DNA Embedding Extraction

```bash
# Activate DNABERT-2 environment
mamba activate ./env

# Extract embeddings from single sequence
python scripts/extract_dna_embeddings.py \
  --sequence "ACGTTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC" \
  --pooling mean \
  --device auto

# Extract embeddings from CSV file
python scripts/extract_dna_embeddings.py \
  --input examples/data/dev.csv \
  --output results/embeddings.npy \
  --config configs/extract_dna_embeddings_config.json
```

**Parameters:**
- `--input, -i`: Path to CSV, TSV, or FASTA with DNA sequences (required for batch)
- `--sequence, -s`: Single DNA sequence string (required for single)
- `--output, -o`: Output `.npy` path (optional)
- `--config, -c`: Configuration file (optional)
- `--pooling`: Pooling strategy - "cls", "mean", "max" (default: "mean")
- `--batch_size`: Number of sequences per inference batch
- `--max_length`: Maximum tokenized sequence length
- `--validate_sequences`: Validate the DNA alphabet before loading the model
- `--device`: Device to use - "auto", "cuda", "cpu" (default: "auto")

#### Sequence Similarity Analysis

```bash
# Analyze similarity in CSV file
python scripts/analyze_sequence_similarity.py \
  --input examples/data/dev.csv \
  --metric cosine \
  --clusters 2 \
  --visualize \
  --output results/similarity/

# Pairwise comparison of two sequences
python scripts/analyze_sequence_similarity.py \
  --seq1 "ACGTTAGCATCGGATCTATCTATCGACACTTGGTTATC" \
  --seq2 "ACGTTCGCATCGGATCTATCTATCGACACTTGGTTATC" \
  --metric cosine
```

**Parameters:**
- `--input, -i`: CSV, TSV, or FASTA with DNA sequences (optional)
- `--seq1, --seq2`: Two sequences for pairwise comparison (optional)
- `--metric`: Similarity metric - "cosine", "euclidean" (default: "cosine")
- `--clusters`: Number of K-means clusters (default: 2)
- `--visualize`: Create PCA visualization plots (flag)

#### DNA Sequence Prediction

```bash
export DNABERT2_MODEL_ROOTS="/data1024/macromnex/evidence/dnabert2_mcp/artifacts"

# Predict single sequence
python scripts/predict_dna_sequences.py \
  --sequence "ACGTTAGCATCGGATCTATCTATCGACACTTGGTTATC" \
  --model_path "$DNABERT2_MODEL_ROOTS/classification/model" \
  --device auto

# Batch prediction
python scripts/predict_dna_sequences.py \
  --input examples/data/test.csv \
  --model_path "$DNABERT2_MODEL_ROOTS/classification/model" \
  --output results/predictions.csv
```

`--max_length` controls tokenization length and `--batch_size` controls how
many sequences are scored per forward pass.
`--model_path` is required and must point to a complete, trusted model directory.

#### DNA Sequence Classification (Model Training)

```bash
export DNABERT2_MODEL_ROOTS="/data1024/macromnex/evidence/dnabert2_mcp/artifacts"

# Train classification model with LoRA
python scripts/classify_dna_sequences.py \
  --input examples/data \
  --output "$DNABERT2_MODEL_ROOTS/classification" \
  --epochs 3 \
  --seed 42 \
  --use_lora \
  --learning_rate 2e-5
```

---

## MCP Server Installation

### Option 1: Manual Installation for Claude Code (Recommended)

```bash
# Add MCP server using the environment created by quick_setup.sh
claude mcp add DNABERT_2 -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify installation
claude mcp list
```

### Option 2: Generate an MCP client configuration with FastMCP

```bash
# Activate main environment
mamba activate ./env

# Generate a portable configuration without modifying global client settings
fastmcp install mcp-json src/server.py --name DNABERT_2 --with-requirements requirements.txt
```

Add the generated server-name entry to the intended client configuration.
FastMCP emits a top-level object such as `{"DNABERT_2": {...}}`; clients that
require an outer `mcpServers` key need that wrapper added manually. FastMCP also
generates a `uv run` command; for this project's pinned CUDA wheel, prefer the
Option 1 command that uses the already-qualified `env/bin/python`.

### Option 3: Configure in settings.json

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "DNABERT_2": {
      "command": "/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/dnabert2_mcp/env/bin/python",
      "args": ["/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/dnabert2_mcp/src/server.py"]
    }
  }
}
```

---

## Using with Claude Code

After installing the MCP server, you can use it directly in Claude Code.

### Quick Start

```bash
# Start Claude Code
claude
```

### Example Prompts

#### Tool Discovery
```
What tools are available from DNABERT_2?
```

#### Basic DNA Embedding Extraction
```
Use extract_dna_embeddings with input file @examples/data/dev.csv
```

#### Sequence Similarity Analysis with Visualization
```
Use analyze_sequence_similarity on @examples/data/dev.csv with metric "cosine", clusters 3, and visualize set to true
```

#### Long-Running Training Task
```
Submit DNA classification training for dataset in @examples/data using submit_dna_classification with epochs 5 and use_lora true
Then check the job status
```

#### Batch Processing Multiple Files
```
Submit batch embeddings extraction for files:
- @examples/data/train.csv
- @examples/data/dev.csv
- @examples/data/test.csv
```

### Using @ References

In Claude Code, use `@` to reference files and directories:

| Reference | Description |
|-----------|-------------|
| `@examples/data/dev.csv` | Reference a specific data file |
| `@configs/default_config.json` | Reference a configuration file |
| `@results/` | Reference output directory |

---

## Using with Gemini CLI

### Configuration

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "DNABERT_2": {
      "command": "/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/dnabert2_mcp/env/bin/python",
      "args": ["/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/dnabert2_mcp/src/server.py"]
    }
  }
}
```

### Example Prompts

```bash
# Start Gemini CLI
gemini

# Example prompts (same patterns as Claude Code)
> What tools are available from DNABERT_2?
> Use extract_dna_embeddings with file examples/data/dev.csv
> Submit long-running classification training for examples/data
```

---

## Available Tools

The MCP server provides **26 tools** across multiple categories:

### Job Management Tools (5 tools)

| Tool | Description | Parameters |
|------|-------------|------------|
| `get_job_status` | Check job progress | job_id (str) |
| `get_job_result` | Get completed job results | job_id (str) |
| `get_job_log` | View job execution logs | job_id (str), tail (int=50) |
| `cancel_job` | Cancel running job | job_id (str) |
| `list_jobs` | List all jobs | status (str, optional) |

### Synchronous Tools (Fast Operations < 10 min)

| Tool | Description | Est. Runtime | Mock |
|------|-------------|--------------|----------------|
| `extract_dna_embeddings` | Extract DNA embeddings (basic) | 30s - 5min | Utility only |
| `extract_dna_embeddings_v2` | Extract embeddings (enhanced) | 30s - 5min | Utility only |
| `analyze_sequence_similarity` | Sequence similarity analysis | 2-10min | No |
| `predict_dna_sequences` | DNA sequence prediction | 30s - 5min | No |
| `classify_dna_sequences` | Model training (redirects to submit) | >10min | No |

#### extract_dna_embeddings

Extract 768-dimensional embeddings from DNA sequences using DNABERT-2.

**Parameters:**
- `input_file` (str, required): Path to CSV, TSV, or FASTA with DNA sequences
- `output_file` (str, optional): `.npy` output path for embeddings
- `batch_size` (int, default=32): Batch size for processing
- `pooling` (str, default="cls"): Pooling strategy ("cls", "mean", "max")
- `max_seq_length` (int, default=100): Maximum sequence length
- `device` (str, default="auto"): Device ("auto", "cuda", "cpu")

**Example:**
```
Use extract_dna_embeddings with input_file "@examples/data/dev.csv" and pooling "mean"
```

#### analyze_sequence_similarity

Analyze similarity between DNA sequences with clustering and visualization options.

**Parameters:**
- `input_file` (str, optional): CSV, TSV, or FASTA with DNA sequences
- `seq1, seq2` (str, optional): Two sequences for pairwise comparison
- `metric` (str, default="cosine"): Similarity metric ("cosine", "euclidean")
- `clusters` (int, default=2): Number of K-means clusters
- `visualize` (bool, default=False): Create PCA visualization

**Example:**
```
Use analyze_sequence_similarity with input_file "@examples/data/dev.csv", metric "cosine", clusters 3, and visualize true
```

### Submit Tools (Long Operations > 10 min)

| Tool | Description | Est. Runtime |
|------|-------------|--------------|
| `submit_dna_classification` | Background model training | 10-60min |
| `submit_sequence_similarity` | Background similarity analysis | >10min |
| `submit_dna_prediction` | Background prediction | >10min |
| `submit_dna_embeddings` | Background embeddings (large datasets) | >10min |
| `submit_dna_embeddings_v2` | Enhanced background embeddings | >10min |
| `submit_sequence_embeddings` | Layer-specific background embeddings | >10min |
| `submit_batch_dna_embeddings` | Batch embeddings extraction | >10min |
| `submit_batch_sequence_analysis` | Comprehensive batch analysis | >10min |

#### submit_dna_classification

Submit DNA sequence classification training for background processing.

**Parameters:**
- `input_dir` (str, required): Directory with train.csv, dev.csv, test.csv
- `output_dir` (str, optional): Path to save model and results
- `epochs` (int, default=3): Number of training epochs
- `max_length` (int, default=100): Maximum sequence length
- `use_lora` (bool, default=False): Use LoRA for efficient fine-tuning
- `batch_size_train` (int, default=8): Training batch size
- `learning_rate` (float, default=2e-5): Learning rate
- `job_name` (str, optional): Optional name for tracking

**Example:**
```
Submit DNA classification training for dataset in "@examples/data" with epochs 5, use_lora true, and job_name "my_training_job"
```

### Planned Tools (API Ready, Implementation Planned)

| Tool | Description |
|------|-------------|
| `generate_dna_sequences` | DNA sequence generation with Evo2 |
| `predict_variant_effects` | Variant pathogenicity prediction |
| `score_sequences` | Large-scale sequence scoring |
| `submit_dna_generation` | Background DNA sequence generation |
| `submit_variant_effect_prediction` | Background variant effect prediction |
| `submit_sequence_scoring` | Background sequence scoring |
| `submit_phage_genome_design` | Novel phage genome design |
| `submit_batch_dna_generation` | Batch DNA generation |

---

## Examples

### Example 1: Basic DNA Embedding Extraction

**Goal:** Extract embeddings from DNA sequences for downstream analysis

**Using Script:**
```bash
mamba activate ./env
python scripts/extract_dna_embeddings.py \
  --input examples/data/dev.csv \
  --output results/embeddings.npy \
  --pooling mean
```

**Using MCP (in Claude Code):**
```
Use extract_dna_embeddings to process @examples/data/dev.csv with pooling "mean" and save results to results/embeddings.npy
```

**Expected Output:**
- Embeddings shape: (4, 768) for 4 sequences in dev.csv
- Saved as .npy file with metadata
- Processing time depends on device and sequence count

### Example 2: Sequence Classification Training

**Goal:** Train a DNABERT-2 model for binary DNA sequence classification

**Using Script:**
```bash
mamba activate ./env
export DNABERT2_MODEL_ROOTS="/data1024/macromnex/evidence/dnabert2_mcp/artifacts"
python scripts/classify_dna_sequences.py \
  --input examples/data \
  --output "$DNABERT2_MODEL_ROOTS/classification" \
  --epochs 3 \
  --seed 42 \
  --use_lora \
  --learning_rate 2e-5
```

**Using MCP (in Claude Code):**
```
Submit DNA classification training for dataset in @examples/data with epochs 3, seed 42, use_lora true, and output_dir "/data1024/macromnex/evidence/dnabert2_mcp/artifacts/classification"
```

**Expected Output:**
- Complete loadable artifact in `$DNABERT2_MODEL_ROOTS/classification/model/`
- Training metrics and test results
- Job tracking via submit API

### Example 3: Sequence Similarity Analysis

**Goal:** Analyze similarity between DNA sequences with clustering

**Using Script:**
```bash
mamba activate ./env
python scripts/analyze_sequence_similarity.py \
  --input examples/data/dev.csv \
  --metric cosine \
  --clusters 2 \
  --visualize \
  --output results/similarity/
```

**Using MCP (in Claude Code):**
```
Use analyze_sequence_similarity on @examples/data/dev.csv with metric "cosine", clusters 2, and visualize true
```

**Expected Output:**
- Similarity matrix shape follows the selected input fixture (4x4 for `dev.csv`)
- Cluster assignments for each sequence
- PCA visualization plot (if visualization enabled)

### Example 4: Batch Processing Workflow

**Goal:** Process multiple datasets in parallel

**Using MCP (in Claude Code):**
```
Submit batch embeddings extraction for files:
- @examples/data/train.csv
- @examples/data/dev.csv
- @examples/data/test.csv

Use job_name "batch_embeddings_experiment"
```

**Monitor Progress:**
```
List all running jobs
Get job status for the batch job
Get job log with tail 20 to see recent progress
```

---

## Demo Data

The `examples/data/` directory contains sample data for testing:

| File | Description | Sequences | Format | Use With |
|------|-------------|-----------|---------|----------|
| `train.csv` | Training data with binary labels | 12 | sequence,label | Classification training |
| `dev.csv` | Validation data with binary labels | 4 | sequence,label | Testing and validation |
| `test.csv` | Test data with binary labels | 4 | sequence,label | Model evaluation |

The bundled splits are deterministic synthetic fixtures generated with seed
`20261025`. They are disjoint by exact sequence and are documented in
`examples/data/README.md`; they are not a biological benchmark.

### Data Format

All CSV files follow the same format:
```csv
sequence,label
AAAAAGCCTGTGAAGCACAGAGAGCAGCCAGCCAGAGCTGATGCTCAATGGCAGAAACTGCTTAGTCACGCTGAAAGGGAGCCAAGGCAATAGCAGAGTGG,1
ACCTGCTAACAATTAAGGCCTCCAGGTCTACCCTGCAGCTGGGCCTGAGGAGGTCCTCTTGAAAGGAGTGGGTAACAGCGCACTATTGAGGGCCTGTGAAG,0
```

Where:
- `sequence`: DNA sequence string (100 nucleotides each)
- `label`: Binary classification label (0 or 1)

---

## Configuration Files

The `configs/` directory contains configuration templates:

| Config | Description | Parameters |
|--------|-------------|------------|
| `default_config.json` | Shared runtime configuration | Model, trust policy, device |
| `extract_dna_embeddings_config.json` | Embedding extraction settings | Pooling, batch size, device |
| `classify_dna_sequences_config.json` | Training and LoRA configuration | Epochs, seed, learning rate, LoRA settings |
| `analyze_sequence_similarity_config.json` | Similarity metrics and clustering | Metrics, clustering options |
| `predict_dna_sequences_config.json` | Prediction runtime settings | Device, max length, batch size, validation |

### Configuration Example

```json
{
  "model_name": "zhihan1996/DNABERT-2-117M",
  "device": "auto",
  "max_length": 512,
  "batch_size": 16,
  "pooling": "mean"
}
```

Configuration is flat JSON. Precedence is script-specific defaults, then
`configs/default_config.json`, then an explicit `--config` file, then CLI
flags.

---

## Troubleshooting

### Environment Issues

**Problem:** Environment not found
```bash
# Recreate the unified environment
mamba create -p ./env python=3.10 -y
# Reinstall dependencies with quick_setup.sh or requirements.txt
```

**Problem:** Import errors
```bash
# Verify installation in correct environment
source ./env/bin/activate
python -c "import fastmcp, torch, transformers; print('runtime OK')"
```

### MCP Issues

**Problem:** Server not found in Claude Code
```bash
# Check MCP registration
claude mcp list

# Re-add if needed
claude mcp remove DNABERT_2
claude mcp add DNABERT_2 -- $(pwd)/env/bin/python $(pwd)/src/server.py
```

**Problem:** Tools not working
```bash
# Test the server through the asynchronous FastMCP API
mamba activate ./env
python -c "import asyncio; from src.server import mcp; print([tool.name for tool in asyncio.run(mcp.list_tools())])"

# Inspect the registered tools and schemas with the FastMCP 4.1.3 CLI
fastmcp inspect src/server.py
```

### Job Issues

**Problem:** Job stuck in pending
```bash
# Check job directory
ls -la jobs/

# View job metadata
cat jobs/<job_id>/metadata.json
```

**Problem:** Job failed
```
Use get_job_log with job_id "<job_id>" and tail 100 to see error details
```

**Problem:** Model diagnostics appear during CLI execution
- CLI scripts intentionally print progress to stdout.
- MCP server calls redirect those diagnostics to stderr so JSON-RPC remains clean.
- Mock mode is for contract tests only and is not scientific output.

### Model Issues

**Problem:** CUDA out of memory
- Reduce `batch_size` parameter in tool calls
- Use `device` parameter set to "cpu" instead of "auto"
- Process data in smaller chunks

**Problem:** Model download issues
- Check internet connection (models download from Hugging Face)
- Verify sufficient disk space (~500MB for base model)
- Clear transformers cache if corrupted: `rm -rf ~/.cache/huggingface/`

---

## Development

### Running Tests

```bash
# Activate main environment
mamba activate ./env

# Run wire-level MCP integration tests (real model, CPU)
python tests/run_integration_tests.py

# Run the full regression suite
python -m pytest -q
```

### Starting Dev Server

```bash
# Inspect the server without launching the browser UI
mamba activate ./env
fastmcp inspect src/server.py

# Launch the MCP Inspector development UI
fastmcp dev inspector src/server.py
```

### Adding New Tools

1. Add tool function to `src/server.py` with `@mcp.tool()` decorator
2. Implement corresponding script in `scripts/` directory
3. Add configuration template to `configs/`
4. Update this README with tool documentation
5. Add tests to `tests/`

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

- **CPU only**: Works but slower, use smaller batch sizes (batch_size=8)
- **GPU (CUDA)**: Recommended for faster processing (batch_size=32)
- **Memory limited**: Use extract_dna_embeddings_v2 with estimate_memory=true first

---

## License

This project is built on:
- **DNABERT-2**: DNA sequence analysis model (Apache 2.0 License)
- **FastMCP**: Model Context Protocol framework (MIT License)
- **Transformers**: Hugging Face transformer library (Apache 2.0 License)
- **PyTorch**: Deep learning framework (BSD 3-Clause License)

## Credits

Based on [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2) by MAGICS LAB

Original DNABERT-2 paper: "DNABERT-2: Efficient Foundation Model and Benchmark For Multi-Species Genome"
