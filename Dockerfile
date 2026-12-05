# Reproducible build: base image pinned by digest, every Python dependency pinned by
# version AND sha256 hash (requirements.lock). The build runs the full test suite, so an
# image only exists if every invariant test passes.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN python -m pytest -p no:cacheprovider

RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown app /app/out
USER app

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["demo"]
