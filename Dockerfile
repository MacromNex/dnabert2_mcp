FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): the server imports the scripts in-process (needs torch +
# transformers) and jobs run bare `python` from PATH. Locally the server env had no
# torch, so the in-process tools fell back to mock; here everything is in one env.
# DNABERT-2 remote code needs the transformers 4.29 era stack (as in env_py3.8);
# accelerate 0.20 imports pkg_resources, hence setuptools<70.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==1.13.1 --index-url https://download.pytorch.org/whl/cu117
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==2.14.1 "mcp<2" pydantic-settings loguru \
      transformers==4.29.2 tokenizers==0.13.3 "huggingface_hub<0.26" peft==0.3.0 accelerate==0.20.3 \
      einops==0.6.1 "numpy<2" "setuptools<70" pandas scikit-learn==1.2.2 matplotlib seaborn tqdm pyyaml

# Bake DNABERT-2-117M (weights + remote code) into the HF cache; run offline.
ENV HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
RUN HF_HUB_OFFLINE=0 /app/env/bin/python -c "from huggingface_hub import snapshot_download; \
p = snapshot_download('zhihan1996/DNABERT-2-117M', revision='7bce263b15377fc15361f52cfab88f8b586abda0'); print(p)" \
    && mkdir -p /opt/hf/hub/models--zhihan1996--DNABERT-2-117M/refs \
    && echo -n 7bce263b15377fc15361f52cfab88f8b586abda0 > /opt/hf/hub/models--zhihan1996--DNABERT-2-117M/refs/main \
    && /app/env/bin/python -c "from transformers import AutoTokenizer, AutoModel; \
AutoTokenizer.from_pretrained('zhihan1996/DNABERT-2-117M', trust_remote_code=True); \
AutoModel.from_pretrained('zhihan1996/DNABERT-2-117M', trust_remote_code=True); print('DNABERT-2 OK')" \
    && mkdir -p /opt/hf/modules && chmod -R a+rwX /opt/hf

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    DNABERT2_JOBS_DIR=/app/jobs \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
