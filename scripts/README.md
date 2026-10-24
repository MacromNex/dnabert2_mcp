# MCP Scripts

Clean, self-contained scripts extracted from use cases for MCP tool wrapping.

## Design Principles

1. **Minimal Dependencies**: Only essential packages imported
2. **Self-Contained**: Functions inlined where possible
3. **Configurable**: Parameters in config files, not hardcoded
4. **MCP-Ready**: Each script has a main function ready for MCP wrapping

## Scripts

| Script | Description | Repo Dependent | Config |
|--------|-------------|----------------|--------|
| `extract_dna_embeddings.py` | Extract sequence embeddings | No | `configs/extract_dna_embeddings_config.json` |
| `classify_dna_sequences.py` | Fine-tune for classification | No | `configs/classify_dna_sequences_config.json` |
| `analyze_sequence_similarity.py` | Analyze sequence similarity | No | `configs/analyze_sequence_similarity_config.json` |
| `predict_dna_sequences.py` | Predict with trained models | No | `configs/predict_dna_sequences_config.json` |

## Usage

```bash
# Activate the unified runtime (prefer mamba over conda)
mamba activate ./env  # or: conda activate ./env
export DNABERT2_MODEL_ROOTS="/data1024/macromnex/evidence/dnabert2_mcp/artifacts"

# Extract embeddings from sequences
python scripts/extract_dna_embeddings.py --input examples/data/test.csv --output results/embeddings.npy

# Single sequence embedding
python scripts/extract_dna_embeddings.py --sequence "ACGTTAGC" --pooling mean

# Batch embeddings (one model invocation per file, one aggregate manifest)
python scripts/batch_extract_embeddings.py --input_files examples/data/dev.csv examples/data/test.csv --output results/batch-embeddings

# Train classification model
python scripts/classify_dna_sequences.py --input examples/data --output "$DNABERT2_MODEL_ROOTS/classification" --epochs 3 --seed 42 --use_lora

# Analyze sequence similarity
python scripts/analyze_sequence_similarity.py --input examples/data/test.csv --metric cosine --clusters 2 --visualize

# Make predictions
python scripts/predict_dna_sequences.py --input examples/data/test.csv --model_path "$DNABERT2_MODEL_ROOTS/classification/model" --output results/predictions.csv

# With custom config
python scripts/extract_dna_embeddings.py --input FILE --output FILE --config configs/custom.json
```

## Dependencies

### Essential (All Scripts)
- `numpy`: Array operations
- `torch`: Deep learning framework
- `transformers`: DNABERT-2 model access
- Built-ins: `pathlib`, `json`, `argparse`, `csv`

### Optional
- `pandas`: Advanced CSV handling (classification, prediction)
- `scikit-learn`: Metrics and clustering
- `peft`: LoRA fine-tuning (classification only)
- `matplotlib`, `seaborn`: Visualization (similarity only)

### Installation
```bash
# Essential packages (already in environment)
mamba install numpy torch transformers

# Optional packages
mamba install pandas scikit-learn matplotlib seaborn
pip install peft  # For LoRA support
```

## Shared Library

Common functions are in `scripts/lib/`:
- `io.py`: File loading/saving (CSV, JSON, numpy)
- `utils.py`: General utilities (config, device, validation)

## Configuration

Each script supports JSON configuration files in `configs/`:

```bash
# Use specific config
python scripts/extract_dna_embeddings.py --config configs/extract_dna_embeddings_config.json --input FILE

# Override config parameters
python scripts/extract_dna_embeddings.py --input FILE --pooling max --device cuda
```

### Configuration Files
- `default_config.json`: Base settings for all scripts
- `extract_dna_embeddings_config.json`: Embedding extraction settings
- `classify_dna_sequences_config.json`: Training configuration with LoRA options
- `analyze_sequence_similarity_config.json`: Similarity metrics and clustering
- `predict_dna_sequences_config.json`: Prediction and evaluation settings

## For MCP Wrapping (Step 6)

Each script exports a main function that can be wrapped:
```python
from scripts.extract_dna_embeddings import run_extract_dna_embeddings

# In MCP tool:
@mcp.tool()
def extract_embeddings(input_file: str, output_file: str = None, pooling: str = "mean"):
    return run_extract_dna_embeddings(input_file, output_file=output_file, pooling=pooling)
```

### Main Functions
- `run_extract_dna_embeddings()`: Extract embeddings from sequences
- `run_classify_dna_sequences()`: Fine-tune classification model
- `run_analyze_sequence_similarity()`: Compute sequence similarities
- `run_predict_dna_sequences()`: Make predictions with models

### Return Format
All functions return dictionaries containing:
- **Primary results**: Main computation output
- **Output files**: Paths to saved files (if any)
- **Metadata**: Configuration and execution info

### Error Handling
- Input validation with clear messages
- Automatic device detection (CUDA/CPU)
- Graceful fallbacks for optional features
- File existence checking

## Testing

Scripts have been tested with:
- ✅ Syntax and import validation
- ✅ Single sequence processing
- ✅ File-based processing
- ✅ Configuration loading
- ✅ Error handling

## Performance Notes

- Model loading is optimized (caching, device auto-detection)
- Memory usage is minimized with appropriate batch sizes
- Progress reporting for long operations
- CPU/GPU automatic selection with fallbacks
