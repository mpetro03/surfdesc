# Container for the surfdesc HTTP service.
#   docker build -t surfdesc .
#   docker run --rm -p 8000:8000 surfdesc      -> http://127.0.0.1:8000/docs

# One pinned Python for the service (the library itself is tested on 3.10-3.13 in CI).
FROM python:3.12-slim

# No .pyc files in the image; logs go straight to the container output.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the package first and the service code after, so editing service/app.py
# reuses the cached dependency layer instead of reinstalling numpy and scipy.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[service]"

COPY service ./service

# Don't run as root inside the container.
RUN useradd --create-home --uid 1000 app
USER app

# Cloud platforms tell the app which port to use; default to 8000.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"

# 0.0.0.0, not 127.0.0.1: listen on the container's network interface so
# requests from outside the container can reach the server.
CMD ["sh", "-c", "exec uvicorn service.app:app --host 0.0.0.0 --port ${PORT}"]
