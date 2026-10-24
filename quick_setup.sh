#!/bin/bash
# Reproducible DNABERT-2 MCP setup.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_DIR="${DNABERT2_ENV_DIR:-$ROOT/env}"
CACHE_DIR="${DNABERT2_CACHE_DIR:-$ROOT/.cache}"
TMP_DIR="${DNABERT2_TMP_DIR:-$ROOT/tmp}"
TORCH_DIR="$CACHE_DIR/wheels"
TORCH_WHEEL="$TORCH_DIR/torch-1.13.1+cu117-cp310-cp310-linux_x86_64.whl"
TORCH_URL="${DNABERT2_TORCH_URL:-https://mirrors.aliyun.com/pytorch-wheels/cu117/torch-1.13.1%2Bcu117-cp310-cp310-linux_x86_64.whl}"
TORCH_SHA256="14c5c9db09df8cf1b3942a3479c779da6e293a84a162d8a6ac71e2bde30e30c5"
PIP_INDEX="${DNABERT2_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"

export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CACHE_DIR/pip}"
export TMPDIR="${TMPDIR:-$TMP_DIR}"
export HF_HOME="${HF_HOME:-$CACHE_DIR/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$CACHE_DIR/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$CACHE_DIR/matplotlib}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

mkdir -p "$(dirname "$ENV_DIR")" "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" "$TORCH_DIR"

if [[ "${1:-}" == "--check" ]]; then
  command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
  command -v sha256sum >/dev/null || { echo "sha256sum is required" >&2; exit 1; }
  echo "setup check: ok"
  echo "environment: $ENV_DIR"
  echo "pip index: $PIP_INDEX"
  echo "torch wheel: $TORCH_WHEEL"
  exit 0
fi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  if command -v mamba >/dev/null 2>&1; then
    mamba create -p "$ENV_DIR" python=3.10 pip -y
  elif command -v conda >/dev/null 2>&1; then
    conda create -p "$ENV_DIR" python=3.10 pip -y
  else
    base_python="${DNABERT2_BASE_PYTHON:-python3.10}"
    command -v "$base_python" >/dev/null || {
      echo "Python 3.10 or mamba/conda is required" >&2
      exit 1
    }
    "$base_python" -m venv "$ENV_DIR"
  fi
fi

PYTHON="$ENV_DIR/bin/python"
"$PYTHON" - <<'PY'
import sys

if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"Python 3.10 is required, found {sys.version.split()[0]}")
PY

if [[ ! -f "$TORCH_WHEEL" ]]; then
  curl -fL --connect-timeout 20 --retry 1 --retry-delay 5 --max-time 1800 \
    -o "$TORCH_WHEEL.part" "$TORCH_URL"
  mv "$TORCH_WHEEL.part" "$TORCH_WHEEL"
fi
printf '%s  %s\n' "$TORCH_SHA256" "$TORCH_WHEEL" | sha256sum -c -
"$PYTHON" -m pip install --index-url "$PIP_INDEX" --no-deps "$TORCH_WHEEL"
"$PYTHON" -m pip install --index-url "$PIP_INDEX" -r "$ROOT/requirements.txt"
"$PYTHON" -m pip check

"$PYTHON" - <<'PY'
import fastmcp
import sys
import torch
import transformers

print(f"Python: {sys.version.split()[0]}")
print(f"fastmcp: {fastmcp.__version__}")
print(f"torch: {torch.__version__}")
print(f"transformers: {transformers.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
PY

echo "DNABERT-2 MCP setup complete: $ENV_DIR"
