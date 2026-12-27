# ── Build stage ────────────────────────────────────────────────────────────────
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
# CPU-only torch: Azure Container Apps has no GPU, and the default PyPI wheel
# pulls CUDA libraries that this image never uses.
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install --force-reinstall --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu


# ── Runtime stage ──────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# libgomp1 is required by torch/faiss CPU builds.
# tesseract + Telugu/English data keep the OCR fallback available for scanned PDFs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        tesseract-ocr \
        tesseract-ocr-tel \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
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
    HF_HOME=/home/appuser/.cache/huggingface \
    XDG_CACHE_HOME=/home/appuser/.cache

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY . .

# Non-root user. /app/data holds uploaded PDFs and the FAISS index.
# Cache dirs hold BGE-M3 and tinyasr model downloads.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/documents /app/data/vectors \
        /home/appuser/.cache/huggingface /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser
USER appuser

EXPOSE 7860

# Azure Container Apps maps ingress to this port. PORT can be overridden.
CMD ["python", "app.py"]
