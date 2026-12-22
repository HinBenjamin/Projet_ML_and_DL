# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1 \
    MLFLOW_TRACKING_URI=file:///app/mlruns

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Dependencies first: they change far less often than the source.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# CPU-only torch first: the default wheel drags in ~2 GB of CUDA that a model
# server running a calibrated linear model never touches. The second install
# then sees torch as satisfied.
RUN uv pip install --system --no-cache torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache .

COPY configs ./configs

# The registry and the splits are mounted, not baked in: the image carries no
# patient-derived data, and a promotion does not require a rebuild.
VOLUME ["/app/mlruns", "/app/data", "/app/logs"]

RUN useradd --create-home --uid 10001 amr && chown -R amr /app
USER amr

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["amr", "serve", "--host", "0.0.0.0", "--port", "8000"]
