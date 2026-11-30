# DNABERT-2 MCP

**DNA sequence embeddings and analysis with the DNABERT-2 foundation model via Docker**

An MCP (Model Context Protocol) server for [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2), a transformer model pre-trained on multi-species genomes. The DNABERT-2-117M weights are baked into the image. Core capabilities:
- Extract 768-dimensional DNA sequence embeddings
- Analyze similarity between DNA sequences using embeddings
- Fine-tune DNABERT-2 for binary or multi-class sequence classification
- Make predictions with trained DNABERT-2 models
- Run large embedding, similarity, prediction, and training jobs in the background with full job tracking

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/dnabert2_mcp:latest
claude mcp add dnabert2 -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/dnabert2_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/dnabert2_mcp.git
cd dnabert2_mcp
docker build -t dnabert2_mcp:latest .
claude mcp add dnabert2 -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` dnabert2_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.

The DNABERT-2-117M weights and remote code are baked into the image (`HF_HOME=/opt/hf`, offline mode), so no download happens at runtime.

**Requirements:**
- Docker with GPU support (`nvidia-docker` or Docker with NVIDIA runtime)
- Claude Code installed
- Git (for Approach 2, to clone the repository)

**About the Docker Flags:**
- `-i` — Interactive mode for Claude Code
- `--rm` — Automatically remove container after exit
- `` --user `id -u`:`id -g` `` — Runs the container as your current user, so output files are owned by you (not root)
- `--gpus all` — Grants access to all available GPUs
- `--ipc=host` — Uses host IPC namespace for better performance
- `-v` — Mounts your project directory so the container can access your data

---

## Verify Installation

After adding the MCP server, you can verify it's working:

```bash
# List registered MCP servers
claude mcp list

# You should see 'dnabert2' in the output
```

In Claude Code, you can now use all 26 DNABERT-2 tools (tools marked *placeholder* return `status: "planned"` and do nothing yet):
- `extract_dna_embeddings` — Extract DNA sequence embeddings using DNABERT (fast operation for <1000 sequences)
- `extract_dna_embeddings_v2` — Extract DNA sequence embeddings using enhanced DNABERT script with shared library
- `analyze_sequence_similarity` — Analyze similarity between DNA sequences using DNABERT-2 embeddings
- `predict_dna_sequences` — Make predictions on DNA sequences using DNABERT-2
- `classify_dna_sequences` — Fine-tune DNABERT-2 for DNA sequence classification
- `submit_dna_embeddings` — Submit DNA embedding extraction for background processing (large datasets)
- `submit_dna_embeddings_v2` — Submit enhanced DNA embedding extraction for background processing
- `submit_batch_dna_embeddings` — Submit batch DNA embedding extraction for multiple sequence files
- `submit_sequence_embeddings` — Submit sequence embeddings extraction for background processing
- `submit_sequence_similarity` — Submit sequence similarity analysis for background processing
- `submit_dna_prediction` — Submit DNA sequence prediction for background processing
- `submit_dna_classification` — Submit DNA sequence classification training for background processing
- `generate_dna_sequences` — Generate DNA sequences from prompts (*placeholder*)
- `predict_variant_effects` — Predict variant pathogenicity effects for small variant sets (*placeholder*)
- `score_sequences` — Score DNA sequences for quality assessment (*placeholder*)
- `submit_dna_generation` — Submit DNA sequence generation for background processing (*placeholder*)
- `submit_variant_effect_prediction` — Submit variant effect prediction for large variant sets (*placeholder*)
- `submit_sequence_scoring` — Submit large-scale sequence scoring for background processing (*placeholder*)
- `submit_phage_genome_design` — Submit novel phage genome design for background processing (*placeholder*)
- `submit_batch_dna_generation` — Submit batch DNA generation for multiple prompt files (*placeholder*)
- `submit_batch_sequence_analysis` — Submit batch sequence analysis (scoring + embeddings) for multiple files (*placeholder*)
- `get_job_status` — Get the status of a submitted job
- `get_job_result` — Get the results of a completed job
- `get_job_log` — Get log output from a running or completed job
- `cancel_job` — Cancel a running job
- `list_jobs` — List all submitted jobs

---

## Next Steps

- **Detailed documentation**: See [detail.md](detail.md) for comprehensive guides on:
  - Local conda environment setup (alternative to Docker)
  - Standalone scripts (embeddings, similarity, prediction, classification training)
  - MCP server installation options and Gemini CLI configuration
  - Available tools with parameters
  - Example workflows, demo data format, and configuration files
  - Troubleshooting, development, and performance guidelines

---

## Usage Examples

Once registered, you can use the DNABERT-2 tools directly in Claude Code. Here are some common workflows:

### Example 1: DNA Embedding Extraction

```
I have DNA sequences in /path/to/sequences.csv (with a 'sequence' column). Can you extract DNABERT-2 embeddings using extract_dna_embeddings and report the embedding shape and summary statistics?
```

### Example 2: Embeddings Saved for Downstream Analysis

```
Use extract_dna_embeddings on /path/to/promoters.csv with batch_size 16 and save the embeddings to /path/to/results/promoter_embeddings/ so I can use them for clustering later.
```

### Example 3: Large Dataset in the Background

```
I have 5,000 sequences in /path/to/large_dataset.csv. Can you submit them for embedding extraction using submit_dna_embeddings with output_dir /path/to/results/embeddings/, and track the job until it completes?
```

---

## Troubleshooting

**Docker not found?**
```bash
docker --version  # Install Docker if missing
```

**GPU not accessible?**
- Ensure NVIDIA Docker runtime is installed
- Check with `docker run --gpus all ubuntu nvidia-smi`

**Claude Code not found?**
```bash
# Install Claude Code
npm install -g @anthropic-ai/claude-code
```

**A tool returns `status: "planned"`?**
- Generation, variant-effect, scoring, and phage-design tools are placeholders and are not implemented yet. Use the embedding, similarity, prediction, and classification tools.

**Pooling or k-mer settings seem to have no effect?**
- `extract_dna_embeddings` currently uses mean pooling even when `pooling="cls"` is requested, and ignores `kmer` and `max_seq_length`.

**CUDA out of memory?**
- Reduce `batch_size`, or set `device` to `"cpu"`.

---

## License

Based on [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2) by MAGICS LAB — Apache 2.0
