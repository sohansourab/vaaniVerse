# ══════════════════════════════════════════════════════════════════════════════
# Build stage ═════════════════════════════════════════════════════════════════
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt ./
# Install CPU-only torch BEFORE requirements.txt, then pin that exact wheel.
# The default PyPI torch wheel is the CUDA build and pulls multi-GB nvidia-*
# libraries. Force-reinstalling CPU torch afterwards does not remove those
# leftovers, which is what filled the 8Gi Azure Container Apps disk. Pinning
# keeps FlagEmbedding / sentence-transformers from replacing the CPU wheel.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip freeze | grep -E '^torch==' > /tmp/constraints-torch.txt \
    && test -s /tmp/constraints-torch.txt \
    && pip install --no-cache-dir -c /tmp/constraints-torch.txt -r requirements.txt \
    && python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); assert torch.version.cuda is None, torch.version.cuda" \
    && if pip list --format=freeze | grep -Eq '^(nvidia-|cuda-|cuda_|triton==)'; then \
         echo "ERROR: CUDA/nvidia packages were installed into a CPU-only image" >&2; \
         pip list --format=freeze | grep -Ei '^(nvidia-|cuda-|cuda_|triton==|torch==)' >&2; \
         exit 1; \
       fi \
    && rm -f /tmp/constraints-torch.txt


# ══════════════════════════════════════════════════════════════════════════════
# Runtime stage ═══════════════════════════════════════════════════════════════
FROM python:3.12-slim AS runtime

# libgomp1 is required by torch/faiss CPU builds.
# tesseract + Telugu/English data keep the OCR fallback available for scanned PDFs.
# ffmpeg converts uploaded/microphone audio for tinyasr voice input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        tesseract-ocr \
        tesseract-ocr-tel \
        tesseract-ocr-eng \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=7860 \
    HOST=0.0.0.0 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    EMBEDDING_DEVICE=cpu \
    EMBEDDING_BATCH_SIZE=16 \
    LLM_PROVIDER=groq \
    VECTOR_BACKEND=faiss \
    HYBRID_ENABLED=true \
    OCR_DPI=300 \
    HF_HOME=/tmp/hf_cache \
    XDG_CACHE_HOME=/tmp/.cache

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY . .

# Non-root user. /app/data holds uploaded PDFs and the FAISS index.
# Cache dirs hold BGE-M3 and tinyasr model downloads.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/documents /app/data/vectors \
        /tmp/hf_cache /tmp/.cache \
    && chown -R appuser:appuser /app /tmp/hf_cache /tmp/.cache
USER appuser

EXPOSE 7860

# Azure Container Apps maps ingress to this port. PORT can be overridden.
CMD ["python", "app.py"]
