# DNABERT-2 Examples

This directory contains standalone Python scripts demonstrating common use cases for DNABERT-2. All scripts are self-contained and can be run independently after setting up the environment.

## Quick Setup

```bash
# Activate the unified runtime
mamba activate ./env
```

## Available Scripts

### 1. DNA Sequence Embedding Extraction (`use_case_1_extract_embeddings.py`)

Extract 768-dimensional embeddings from DNA sequences using DNABERT-2.

**Features:**
- Single sequence or batch processing
- Mean or max pooling strategies
- Supports both transformers v4.28 and newer versions
- Export embeddings to NumPy format

**Examples:**
```bash
# Single sequence
python use_case_1_extract_embeddings.py \
    --sequence "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC" \
    --pooling mean

# Batch processing
python use_case_1_extract_embeddings.py \
    --file data/test.csv \
    --output embeddings.npy \
    --pooling max
```

### 2. DNA Sequence Classification (`use_case_2_sequence_classification.py`)

Fine-tune DNABERT-2 for binary or multi-class classification tasks.

**Features:**
- LoRA support for memory-efficient training
- Automatic evaluation and metrics
- GPU/CPU compatible
- Configurable training parameters
- Saves a reloadable model, tokenizer, label map, metadata, and manifest

**Examples:**
```bash
# Basic fine-tuning
python use_case_2_sequence_classification.py \
    --data_path data \
    --epochs 3 \
    --max_length 100

# Memory-efficient training with LoRA
python use_case_2_sequence_classification.py \
    --data_path data \
    --epochs 5 \
    --use_lora \
    --output_dir ../results
```

The command writes evaluation output to `results/test_results.txt` and the
reloadable model artifact to `results/model/`.
To use that artifact with the shared prediction script, add
`results/` to `DNABERT2_MODEL_ROOTS`.

### 3. DNA Sequence Similarity Analysis (`use_case_3_sequence_similarity.py`)

Compute sequence similarities and perform clustering analysis using DNABERT-2 embeddings.

**Features:**
- Cosine similarity and Euclidean distance metrics
- K-means clustering
- PCA visualization
- Pairwise and batch analysis

**Examples:**
```bash
# Compare two sequences
python use_case_3_sequence_similarity.py \
    --seq1 "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC" \
    --seq2 "TGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG" \
    --all_metrics

# Batch analysis with clustering
python use_case_3_sequence_similarity.py \
    --file data/test.csv \
    --metric cosine \
    --clusters 3 \
    --visualize \
    --output_dir similarity_results
```

### 4. DNA Sequence Prediction (`use_case_4_predict_sequence.py`)

Make predictions using pre-trained or fine-tuned DNABERT-2 models.

**Features:**
- Load custom fine-tuned models
- Batch prediction support
- Confidence scoring
- Performance metrics calculation

**Examples:**
```bash
# Single sequence prediction
export DNABERT2_MODEL_ROOTS="$(cd ../results && pwd)"
python use_case_4_predict_sequence.py \
    --model_path ../results/model \
    --sequence "ACGTAGCATCGGATCTATCTATCGATCTACGAGCATCTCGTTAGC"

# Batch predictions with metrics
python use_case_4_predict_sequence.py \
    --model_path ../results/model \
    --file data/test.csv \
    --output predictions.csv \
    --batch_size 32
```

## Data Directory

The `data/` subdirectory contains sample DNA sequence datasets:

- `train.csv`: 12 DNA sequences with binary labels for training
- `dev.csv`: 4 DNA sequences with binary labels for validation
- `test.csv`: 4 DNA sequences with binary labels for testing

**Data Format:**
```csv
sequence,label
ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC,1
TGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG,0
```

## Common Parameters

All scripts support these common parameters:

- `--help`: Show detailed help and parameter descriptions
- `--sequence`: Single DNA sequence for processing
- `--file`: CSV file path for batch processing
- `--output`: Output file path for saving results

## Performance Tips

1. **GPU Usage**: Scripts automatically detect and use GPU if available
2. **Memory Management**: Reduce batch sizes if you encounter out-of-memory errors
3. **Sequence Length**: Keep sequences under 1000 nucleotides for optimal performance
4. **LoRA Training**: Use `--use_lora` flag for memory-efficient fine-tuning

## Troubleshooting

**Model Loading Issues:**
```bash
# Ensure you're in the correct environment
mamba activate ./env

# Verify transformers installation
python -c "import transformers; print(transformers.__version__)"
```

**CUDA Issues:**
```bash
# Check CUDA availability
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

**Memory Errors:**
- Reduce batch size with `--batch_size` parameter
- Use CPU-only mode if GPU memory is insufficient
- Enable LoRA training with `--use_lora` for fine-tuning

## Expected Outputs

### Embedding Extraction
- NumPy array with shape `(n_sequences, 768)`
- Console output showing embedding statistics

### Classification Training
- Model checkpoints in output directory
- Training logs with loss and accuracy
- Test set evaluation results

### Similarity Analysis
- Pairwise similarity matrix
- Clustering results CSV
- Visualization plots (if enabled)

### Prediction
- CSV file with predictions and confidence scores
- Performance metrics (if true labels available)
- Console output with example predictions
