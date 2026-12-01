# syntax=docker/dockerfile:1
#
# Image of the qih HTTP API.  Build context = repository root, so that the
# framework in src/ is installed as a regular package:
#   docker build -f api/Dockerfile -t qih-api .
# Only runtime dependencies are installed (no jupyter, no pytest in the final
# stage); the monograph and the private documents never enter the context
# (see .dockerignore).

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /srv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY api/requirements.txt api/requirements-dev.txt ./api/
RUN pip install --upgrade pip \
    && pip install . -r api/requirements.txt

COPY api/app ./api/app

# Test stage: docker build -f api/Dockerfile --target test .
FROM base AS test
RUN pip install -r /srv/api/requirements-dev.txt
WORKDIR /srv/api
COPY api/tests ./tests
COPY api/pytest.ini ./
CMD ["pytest", "-q"]

# Runtime stage (default target).
FROM base AS runtime
RUN useradd --create-home --uid 1000 qih \
    && mkdir -p /tmp/matplotlib /tmp/numba \
    && chown -R qih:qih /tmp/matplotlib /tmp/numba
USER qih
WORKDIR /srv/api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]


# AWS Lambda stage: the same web server, run by the Lambda Web Adapter
# extension (it translates Lambda invocations into HTTP requests to port 8000).
#   docker build -f api/Dockerfile --target lambda .
FROM runtime AS lambda
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.8.4 /lambda-adapter /opt/extensions/lambda-adapter
ENV AWS_LWA_PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/api/health
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Keep the plain container as the default build target.
FROM runtime
