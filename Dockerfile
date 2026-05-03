# Build a CUDA-enabled wyoming-faster-whisper image
# Based on NVIDIA's CUDA 12 runtime + cuDNN, then layer in wyoming-faster-whisper
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        ca-certificates \
        netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# Install wyoming-faster-whisper from PyPI
# This pulls in faster-whisper and ctranslate2 with CUDA support
RUN pip3 install --upgrade pip && \
    pip3 install wyoming-faster-whisper

# Data directory for model storage
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 10300

# Entry point matches the rhasspy/wyoming-whisper interface so existing
# command lines work unchanged
ENTRYPOINT ["python3", "-m", "wyoming_faster_whisper"]
CMD ["--help"]
