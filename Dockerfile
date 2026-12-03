# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Similar Question Finder API
#
# Build (CPU, default):
#   docker build -t similar-questions-api .
# Build (CUDA 12.6 torch wheels; run with --gpus all):
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 -t similar-questions-api .
#
# Run:
#   docker run -p 8000:8000 -e DQF_API_KEY=... -v "$(pwd)/data:/app/data" similar-questions-api
#
# Hardening:
#   - slim, multi-stage image: no compilers in the runtime layer
#   - runs as an unprivileged user (uid 10001), not root
#   - only runtime dependencies (requirements.txt), no test/notebook tooling
#   - model + index are mounted at runtime, never baked into the image
# ─────────────────────────────────────────────────────────────────────────────

ARG PYTHON_VERSION=3.12

# ── Stage 1: build the virtualenv ─────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS builder
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
# torch first, from the selected wheel index, then everything else.
RUN pip install --upgrade pip \
 && pip install "torch>=2.8.0" --index-url "${TORCH_INDEX_URL}" \
 && pip install -r /tmp/requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/data/models/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/data/models/st_cache \
    DQF_ENABLE_DOCS=0

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app api/ /app/api/
COPY --chown=app:app src/ /app/src/
COPY --chown=app:app config.yaml /app/config.yaml
RUN mkdir -p /app/data && chown app:app /app/data

USER app
VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# One worker per container: each worker loads the full model into memory.
# Scale with replicas. --proxy-headers is off: put a trusted proxy in front
# and set DQF_TRUSTED_PROXY=1 only if you control it.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-server-header"]
