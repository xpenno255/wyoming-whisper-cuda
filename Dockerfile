# Build a CUDA-enabled wyoming-faster-whisper image
# Based on NVIDIA's CUDA 12 runtime + cuDNN, then layer in wyoming-faster-whisper
# CUDA 12.9 base: 12.4's cuBLAS has no Blackwell (sm_120) kernels and fails with
# CUBLAS_STATUS_NOT_SUPPORTED on RTX PRO Blackwell cards
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04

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
# This pulls in faster-whisper and ctranslate2 with CUDA support. The [hass]
# extra (wyoming-faster-whisper >= 3.6) enables --hass-token: it biases
# transcription toward the entity, area and alias names exposed in Home Assistant.
# ctranslate2 >= 4.6 is required for Blackwell (compute capability 12.0) GPUs.
RUN pip3 install --upgrade pip && \
    pip3 install "wyoming-faster-whisper[hass]" "ctranslate2>=4.6"

# Data directory for model storage
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 10300

# Entry point matches the rhasspy/wyoming-whisper interface so existing
# command lines work unchanged
ENTRYPOINT ["python3", "-m", "wyoming_faster_whisper"]
CMD ["--help"]
