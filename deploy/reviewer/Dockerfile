# The live reviewer: checks new paintings and keeps the zoomable map's tiles up to date.
# Built from the repository root (see compose.yaml next to this file).
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /bin/uv
WORKDIR /app
# osmium (reading OpenStreetMap water for the map tiles) needs libexpat
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev
COPY project.json ./
COPY pipeline ./pipeline
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "pipeline/admin.py", "review", "--watch"]
