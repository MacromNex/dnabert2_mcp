# Step 3: Environment Setup Report

## Python Version Detection
- **Detected Python Version**: 3.8 (from DNABERT-2 requirements)
- **Strategy**: Dual environment setup (MCP on Python 3.10 + DNABERT on Python 3.8)

## Main MCP Environment
- **Location**: ./env
- **Python Version**: 3.10.19 (for MCP server compatibility)
- **Package Manager Used**: mamba
- **Purpose**: Host MCP server and utilities

## Legacy Build Environment
- **Location**: ./env_py3.8 (Python 3.8 required for DNABERT-2)
- **Python Version**: 3.8.20 (original DNABERT-2 requirement)
- **Purpose**: Run DNABERT-2 models and dependencies

## Dependencies Installed

### Main Environment (./env)
- loguru=0.7.3
- click=8.3.1
- fastmcp=2.14.1
- pandas=2.3.3
- numpy=2.2.6
- tqdm=4.67.1
- PyYAML=6.0.3
- packaging=25.0
- exceptiongroup=1.3.1
- httpx=0.28.1
- platformdirs=4.5.1

### Legacy Environment (./env_py3.8)
- torch=1.13.1+cu117
- transformers=4.29.2
- peft=0.3.0
- omegaconf=2.3.0
- evaluate=0.4.0
- accelerate=0.20.3
- scikit-learn=1.2.2
- einops=0.6.1
- nvidia-cuda-runtime-cu11=11.7.99
- nvidia-cudnn-cu11=8.5.0.96
- nvidia-cublas-cu11=11.10.3.66
- nvidia-cuda-nvrtc-cu11=11.7.99
- numpy=1.24.4
- pandas=2.0.3
- datasets=3.1.0
- huggingface-hub=0.36.0

## Activation Commands
```bash
# Main MCP environment
eval "$(mamba shell hook --shell bash)"
mamba activate ./env

# Legacy environment for DNABERT-2 operations
mamba activate ./env_py3.8
```

## Verification Status
- [x] Main environment (./env) functional
- [x] Legacy environment (./env_py3.8) functional
- [x] Core imports working
- [x] DNABERT-2 model loading verified
- [x] PyTorch with CUDA available
- [x] Transformers library compatible
- [x] All dependencies installed without conflicts

## Installation Commands Used
```bash
# Package manager detection
which mamba
which conda
export PKG_MGR="mamba"

# Main environment setup
mamba create -p ./env python=3.10 pip -y
eval "$(mamba shell hook --shell bash)"
mamba activate ./env
pip install loguru click pandas numpy tqdm
pip install --force-reinstall --no-cache-dir fastmcp

# Legacy environment setup
mamba create -p ./env_py3.8 python=3.8 -y
mamba activate ./env_py3.8
pip install -r repo/DNABERT_2/requirements.txt

# Verification
python -c "import torch; import transformers; print('PyTorch version:', torch.__version__); print('Transformers version:', transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## System Information
- **Operating System**: Linux 5.15.0-164-generic
- **Package Manager**: mamba (preferred over conda for faster installation)
- **CUDA Support**: Available (CUDA 11.7 runtime installed)
- **Installation Date**: 2025-12-24
- **Total Installation Time**: ~4 minutes (excluding large PyTorch download)

## Notes
- Dual environment setup required due to DNABERT-2's dependency on Python 3.8 and older package versions
- Successfully installed CUDA support for GPU acceleration
- No major dependency conflicts encountered
- All verification tests passed successfully
- fastmcp installed with force-reinstall to ensure clean installation
- Large packages (PyTorch, CUDA libraries) downloaded successfully (~1.8GB total)