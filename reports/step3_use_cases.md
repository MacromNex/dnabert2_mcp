# Step 3: Use Cases Report

## Scan Information
- **Scan Date**: 2025-12-24
- **Filter Applied**: DNA sequence embedding, genomic sequence classification, variant effect prediction, promoter and enhancer identification
- **Python Version**: 3.8.20 (DNABERT environment)
- **Environment Strategy**: dual (Python 3.10 for MCP + Python 3.8 for DNABERT)

## Use Cases

### UC-001: DNA Sequence Embedding Extraction
- **Description**: Extract 768-dimensional embeddings from DNA sequences using DNABERT-2 with mean or max pooling
- **Script Path**: `examples/use_case_1_extract_embeddings.py`
- **Complexity**: simple
- **Priority**: high
- **Environment**: `./env_py3.8`
- **Source**: README.md Quick Start section, example workflow files

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| sequence | string | Single DNA sequence | --sequence |
| input_file | file | CSV file with sequences | --file |
| pooling | string | Pooling strategy (mean/max) | --pooling |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| embedding | numpy array | 768-dim embedding vector |
| embeddings_file | file | .npy file with batch embeddings |

**Example Usage:**
```bash
python examples/use_case_1_extract_embeddings.py --sequence "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC" --pooling mean
python examples/use_case_1_extract_embeddings.py --file examples/data/test.csv --output embeddings.npy
```

**Example Data**: `examples/data/test.csv`

---

### UC-002: DNA Sequence Classification
- **Description**: Fine-tune DNABERT-2 for binary or multi-class DNA sequence classification with LoRA support
- **Script Path**: `examples/use_case_2_sequence_classification.py`
- **Complexity**: medium
- **Priority**: high
- **Environment**: `./env_py3.8`
- **Source**: finetune/train.py, README.md section 6.2

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| data_path | directory | Folder with train/dev/test.csv | --data_path |
| epochs | integer | Number of training epochs | --epochs |
| max_length | integer | Maximum sequence length | --max_length |
| use_lora | flag | Enable LoRA efficient training | --use_lora |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| trained_model | directory | Fine-tuned model files |
| results | file | Training metrics and results |

**Example Usage:**
```bash
python examples/use_case_2_sequence_classification.py --data_path examples/data --epochs 3 --use_lora
```

**Example Data**: `examples/data/train.csv`, `examples/data/dev.csv`, `examples/data/test.csv`

---

### UC-003: DNA Sequence Similarity Analysis
- **Description**: Compute sequence similarity using DNABERT-2 embeddings with cosine similarity, clustering, and visualization
- **Script Path**: `examples/use_case_3_sequence_similarity.py`
- **Complexity**: medium
- **Priority**: medium
- **Environment**: `./env_py3.8`
- **Source**: Derived from embedding extraction use case, clustering analysis

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| sequences | file/strings | DNA sequences for comparison | --file, --seq1, --seq2 |
| metric | string | Similarity metric (cosine/euclidean) | --metric |
| clusters | integer | Number of K-means clusters | --clusters |
| visualize | flag | Create PCA visualization plots | --visualize |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| similarity_matrix | file | Pairwise similarity scores |
| clustering_results | file | Cluster assignments |
| visualization | file | PCA plots of embeddings |

**Example Usage:**
```bash
python examples/use_case_3_sequence_similarity.py --file examples/data/test.csv --metric cosine --clusters 2 --visualize
```

**Example Data**: `examples/data/test.csv`

---

### UC-004: DNA Sequence Prediction
- **Description**: Make predictions using pre-trained or fine-tuned DNABERT-2 models for classification tasks
- **Script Path**: `examples/use_case_4_predict_sequence.py`
- **Complexity**: simple
- **Priority**: high
- **Environment**: `./env_py3.8`
- **Source**: Derived from training pipeline and model inference patterns

**Inputs:**
| Name | Type | Description | Parameter |
|------|------|-------------|----------|
| model_path | directory | Path to trained model | --model_path |
| sequence | string | Single DNA sequence | --sequence |
| input_file | file | CSV file with sequences | --file |
| batch_size | integer | Batch size for processing | --batch_size |

**Outputs:**
| Name | Type | Description |
|------|------|-------------|
| predictions | object | Class predictions with confidence |
| results_file | file | CSV with predictions and metrics |

**Example Usage:**
```bash
python examples/use_case_4_predict_sequence.py --model_path ./results --file examples/data/test.csv --output predictions.csv
```

**Example Data**: `examples/data/test.csv`

---

## Summary

| Metric | Count |
|--------|-------|
| Total Found | 4 |
| Scripts Created | 4 |
| High Priority | 3 |
| Medium Priority | 1 |
| Low Priority | 0 |
| Demo Data Copied | ✅ |

## Demo Data Index

| Source | Destination | Description |
|--------|-------------|-------------|
| `repo/DNABERT_2/sample_data/train.csv` | `examples/data/train.csv` | 100 DNA sequences with binary labels for training |
| `repo/DNABERT_2/sample_data/dev.csv` | `examples/data/dev.csv` | 100 DNA sequences with binary labels for validation |
| `repo/DNABERT_2/sample_data/test.csv` | `examples/data/test.csv` | 100 DNA sequences with binary labels for testing |

## Data Format

All CSV files follow the same format:
```csv
sequence,label
AAAAAGCCTGTGAAGCACAGAGAGCAGCCAGCCAGAGCTGATGCTCAATGGCAGAAACTGCTTAGTCACGCTGAAAGGGAGCCAAGGCAATAGCAGAGTGG,1
ACCTGCTAACAATTAAGGCCTCCAGGTCTACCCTGCAGCTGGGCCTGAGGAGGTCCTCTTGAAAGGAGTGGGTAACAGCGCACTATTGAGGGCCTGTGAAG,0
```

Where:
- `sequence`: DNA sequence string (100 nucleotides each)
- `label`: Binary classification label (0 or 1)

## Technical Notes

- All scripts include comprehensive error handling
- Support both CPU and GPU execution
- Compatible with transformers v4.29.2 and PyTorch 1.13.1
- Scripts handle both older and newer versions of transformers
- Memory optimization through batch processing
- Visualization capabilities using matplotlib and seaborn
- LoRA support for memory-efficient fine-tuning
- All scripts tested and verified to work with installed environment

## Model Information

- **Base Model**: DNABERT-2-117M from HuggingFace Hub (`zhihan1996/DNABERT-2-117M`)
- **Architecture**: BERT-based with BPE tokenization
- **Embedding Dimension**: 768
- **Supported Tasks**: Embedding extraction, classification, similarity analysis
- **Hardware Requirements**: 2-8GB GPU memory depending on task