FROM ghcr.io/astral-sh/uv:0.13.0 AS uv
FROM python:3.12-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    RAG_OLLAMA_URL=http://host.docker.internal:11434 \
    RAG_INDEX_DIR=/app/.chroma \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 rag \
    && mkdir -p /app/.chroma \
    && chown -R rag:rag /app

WORKDIR /app
COPY --chown=rag:rag pyproject.toml uv.lock .python-version ./
USER rag
RUN uv sync --locked --no-dev --no-cache

COPY --chown=rag:rag rag_agent rag_agent
COPY --chown=rag:rag output/pdf output/pdf

EXPOSE 8000
HEALTHCHECK --start-period=90s --interval=20s --timeout=5s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["uvicorn", "rag_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
