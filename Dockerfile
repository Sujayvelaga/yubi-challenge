# syntax=docker/dockerfile:1
#
# Zero-dependency runtime.  There is nothing to install, so there is nothing to
# drift: the build is reproducible by construction rather than by a lockfile that
# has to be trusted.  The base image is pinned by exact tag; pin by digest
# (python:3.11.11-slim-bookworm@sha256:...) in a fully hermetic environment.

FROM python:3.11.11-slim-bookworm

LABEL org.opencontainers.image.title="voiceaudit" \
      org.opencontainers.image.description="Deterministic invariant verification for autonomous voice agents" \
      org.opencontainers.image.version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY src ./src
COPY data ./data
COPY tests ./tests
COPY run.py ./
COPY README.md SUBMISSION.md ./

# Smoke test at build time: the image fails to build if the engine or its
# invariant suite regresses.  A container that builds but cannot audit is worse
# than no container.
RUN python -m unittest discover -s tests -t tests

ENTRYPOINT ["python", "run.py"]
CMD ["demo"]
