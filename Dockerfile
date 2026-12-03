# VaaniGuard: one-command, reproducible run.
#   docker build -t vaaniguard .
#   docker run --rm -v "$PWD/out:/app/out" vaaniguard            # end-to-end demo + report
#   docker run --rm vaaniguard audit data/sample --out /app/out/audit
#
# Every Python dependency is pinned by version AND sha256 (requirements.lock, produced by
# `uv pip compile --generate-hashes --universal`); pip refuses anything that does not match.
# The base image is pinned to the CPython minor version. For a byte-identical base, pin the
# digest you pulled: FROM python:3.12-slim@sha256:<digest>.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first, so source edits do not invalidate this layer.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY policies ./policies
COPY data ./data
COPY tests ./tests

# Fail the build if the shipped policy pack does not lint.
RUN python -m vaaniguard lint

RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown -R app:app /app
USER app

ENTRYPOINT ["python", "-m", "vaaniguard"]
CMD ["demo", "--out", "/app/out"]
