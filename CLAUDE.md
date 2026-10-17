# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository builds a **CUDA-enabled Docker image** for `wyoming-faster-whisper` (Home Assistant's speech-to-text pipeline). It is **not** a Python application — it is a thin packaging layer around the upstream PyPI package.

Key architectural decisions:

- **Base image:** `nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04` (12.4 has no Blackwell sm_120 cuBLAS kernels) — CUDA 12.x has the broadest AI library compatibility. Do not switch to `slim` or `alpine`; CUDA libraries require glibc and specific shared library locations.
- **Registry:** GHCR (`ghcr.io/<owner>/<repo>:latest`). Uses `GITHUB_TOKEN`, no rate limits for unauthenticated pulls.
- **Tagging:** Only `:latest`. No semver, no multi-arch (amd64 only).
- **Upstream tracking:** The `check-upstream.yml` workflow compares the digest of `rhasspy/wyoming-whisper:latest` against the `io.upstream.digest` label on our last-built image. When different, it calls `build.yml` via `workflow_call` (preferred over `repository_dispatch` — inherits permissions cleanly and shows as a single logical run).

## Common Commands

```bash
# Local build
docker build -t wyoming-whisper-cuda:test .

# Verify image starts and shows help
docker run --rm wyoming-whisper-cuda:test --help

# Verify CUDA libraries are present
docker run --rm --entrypoint bash wyoming-whisper-cuda:test -c "find / -name 'libcublas*' 2>/dev/null"

# Run with GPU (requires nvidia-container-toolkit on host)
docker run --rm --gpus all -p 10300:10300 -v $(pwd)/data:/data \
  wyoming-whisper-cuda:test \
  --model tiny-int8 --language en --device cuda \
  --uri tcp://0.0.0.0:10300 --data-dir /data --download-dir /data
```

## CI/CD

| Workflow | File | Purpose |
|----------|------|---------|
| Build & push | `.github/workflows/build.yml` | Builds Dockerfile, pushes to GHCR. Stores upstream digest in `io.upstream.digest` label. |
| Upstream watcher | `.github/workflows/check-upstream.yml` | Daily cron (03:17 UTC). Compares upstream digest label; calls `build.yml` via `workflow_call` if changed. |

Build triggers: push to `main` touching `Dockerfile` or `build.yml`, manual dispatch, or `workflow_call` from `check-upstream.yml`.

## Important Constraints

- **Do not combine with the rhasspy image as a base.** The rhasspy image is Debian-slim without CUDA. The correct approach is the NVIDIA CUDA base + `pip install wyoming-faster-whisper`.
- **Do not add `LD_LIBRARY_PATH` overrides.** The `nvidia/cuda` base image sets these correctly.
- **No CI tests.** GitHub runners lack GPUs. Runtime testing happens on the homelab.
- **Image size is ~4 GB.** The CUDA + cuDNN runtime is the bulk of this; trimming is not worth the complexity.
- **CTranslate2 + cuDNN version coupling:** If a rebuild produces "could not load cudnn" errors, the ctranslate2 version pulled by `wyoming-faster-whisper` has drifted from the base image's cuDNN. Fix: pin both the base image tag and the `wyoming-faster-whisper` version in the Dockerfile.

## Files

- `Dockerfile` — build definition
- `compose.example.yml` — reference Docker Compose for the homelab
- `.github/workflows/build.yml` — image build and push
- `.github/workflows/check-upstream.yml` — upstream digest watcher
