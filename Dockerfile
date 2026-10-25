# syntax=docker/dockerfile:1
#
# Reproducible environment for the qih framework (PRD Sec. 10: Python 3.11+).
# A single image serves every service in docker-compose.yml; the service picks
# the command (pytest / jupyter / qih CLI / figure generation).

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

# Scientific wheels for numpy/scipy/matplotlib are pre-built on manylinux, so no
# compiler toolchain is needed.  git is kept for provenance inside notebooks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Dependency layer: copy only the metadata first so that editing sources does
# not invalidate the pip cache layer.
COPY pyproject.toml README.md LICENSE ./
COPY src/qih/__init__.py src/qih/__init__.py
RUN pip install --upgrade pip \
    && pip install ".[dev,notebooks]"

# Real sources.  The compose services bind-mount the working tree on top of
# this, so edits on the host are picked up without rebuilding.
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY notebooks ./notebooks
RUN pip install --no-deps -e .

# Non-root user so that files written into the bind-mounted results/ directory
# stay owned by a predictable uid.  Override with `user:` in compose if needed.
RUN useradd --create-home --uid 1000 qih \
    && mkdir -p /workspace/results /tmp/matplotlib /tmp/numba \
    && chown -R qih:qih /workspace /tmp/matplotlib /tmp/numba
USER qih

CMD ["qih", "--help"]
