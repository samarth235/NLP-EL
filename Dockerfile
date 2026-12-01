# Guardrail API image (CPU). Models are not baked in: mount them read-only at /app/models
# (see docker-compose.yml) or fetch them with `python -m src.models.fetch` before starting.
FROM python:3.13-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt .
RUN python -m venv /venv && /venv/bin/pip install --upgrade pip \
 && /venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3" \
 && /venv/bin/pip install -r requirements.txt \
 && /venv/bin/python -m spacy download en_core_web_sm
# Pre-download the retrieval embedding model so the container runs offline.
ENV HF_HOME=/opt/hf
RUN /venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

FROM python:3.13-slim
ENV PATH=/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    GUARDRAIL_STRICT_MODELS=1 GUARDRAIL_AUDIT_PATH=/data/audit/audit.jsonl
RUN useradd --create-home --uid 10001 guardrail && mkdir -p /data/audit /app/models && chown -R guardrail /data /app
COPY --from=build /venv /venv
COPY --from=build /opt/hf /opt/hf
WORKDIR /app
COPY --chown=guardrail config.py pyproject.toml ./
COPY --chown=guardrail src ./src
COPY --chown=guardrail release ./release
USER guardrail
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "src.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
