# syntax=docker/dockerfile:1
# Base image pinned by tag and multi-arch digest (Docker Hub, tag 3.11.11-slim-bookworm).
FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5 AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml ./pyproject.toml
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip setuptools \
    && /opt/venv/bin/python -m pip install --no-deps .


FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5 AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --system --gid 10001 ledger \
    && useradd --system --uid 10001 --gid ledger --create-home --home-dir /home/ledger ledger

COPY --from=builder /opt/venv /opt/venv

USER 10001:10001
WORKDIR /home/ledger

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD ["llmcostledger", "verify"]

ENTRYPOINT ["llmcostledger"]
CMD ["--help"]
