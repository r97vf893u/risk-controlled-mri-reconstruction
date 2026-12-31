# syntax=docker/dockerfile:1
#
# CPU image for the calibration, evaluation, sweep, stress test, and unit tests.
# Training stays on the host (MPS or CUDA), because a Mac container has no
# Metal passthrough and falls back to CPU. See DOCKER.md.

ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

# Agg renders matplotlib without a display.
ENV MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Torch from the CPU wheel index skips the bundled CUDA libraries and keeps the
# image small. Dependencies are copied before source to cache their layer.
COPY requirements.txt requirements-dev.txt ./
RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt \
 && pip install -r requirements-dev.txt

# Copy the whole project (picks up pytest.ini and the tests). .dockerignore
# keeps the .h5 pool, checkpoints, artifacts, and notebooks out.
COPY . .

# Recreate the excluded mount points for a bare `docker run`.
RUN mkdir -p data artifacts checkpoints/reconstructor

# Default runs the device preflight. Override per stage in docker-compose.yml.
CMD ["python", "data/data_processing.py"]
