# Build from the repository root:
#   docker build -f backend/Dockerfile -t vaaniverse-backend .
FROM python:3.12-alpine AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apk add --no-cache binutils
COPY backend/requirements.txt /tmp/requirements.txt
RUN python -m venv --without-pip /opt/venv \
    && pip install --no-cache-dir --only-binary=:all: --target=/opt/venv/lib/python3.12/site-packages -r /tmp/requirements.txt \
    && cd /opt/venv/lib/python3.12/site-packages \
    && find . -type d \( -name "__pycache__" -o -name "tests" \) -prune -exec rm -rf {} + \
    && find . -type f \( -name "*.pyi" -o -name "*.pyx" -o -name "*.pxd" \) -delete \
    && rm -rf pymupdf/mupdf-devel \
    && { find . -type f \( -name "*.so" -o -name "*.so.*" \) -exec strip --strip-unneeded {} + 2>/dev/null || true; }

RUN ls /opt/venv/lib/python3.12/site-packages/fastapi >/dev/null \
    && if ls /opt/venv/lib/python3.12/site-packages | grep -Eiq '^(torch|FlagEmbedding|flagembedding|nvidia|cuda|triton)([-_.]|$)'; then \
         echo "ERROR: heavy ML or CUDA packages found in the slim backend" >&2; exit 1; \
       fi

ADD https://github.com/tesseract-ocr/tessdata_fast/raw/main/tel.traineddata /tmp/tessdata/tel.traineddata
ADD https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata /tmp/tessdata/eng.traineddata

FROM python:3.12-alpine AS runtime

RUN apk add --no-cache libgomp tesseract-ocr \
    && python -m pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip \
              /usr/local/lib/python3.12/test \
              /usr/local/lib/python3.12/idlelib \
              /usr/local/lib/python3.12/tkinter \
              /usr/local/lib/python3.12/turtledemo \
              /usr/share/doc /usr/share/man \
    && adduser -D -u 10001 appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/venv/lib/python3.12/site-packages:/app \
    PATH="/opt/venv/bin:/usr/local/bin:/usr/bin:/bin" \
    TESSDATA_PREFIX=/usr/share/tessdata \
    PORT=7860 \
    LLM_PROVIDER=groq \
    VECTOR_BACKEND=faiss \
    HYBRID_ENABLED=true \
    RERANK_ENABLED=false \
    OCR_ENGINE=tesseract \
    OCR_DPI=300 \
    OCR_WORKERS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /tmp/tessdata/ /usr/share/tessdata/

WORKDIR /app
COPY backend/__init__.py backend/main.py ./backend/
COPY core/ ./core/
COPY ingestion/ ./ingestion/
COPY retrieval/ ./retrieval/
COPY reasoning/ ./reasoning/
COPY data/vectors/vaaniverse_meta.json ./data/vectors/

RUN mkdir -p /app/data/documents /app/data/vectors \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
