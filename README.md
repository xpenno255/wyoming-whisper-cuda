# wyoming-whisper-cuda

A CUDA-enabled build of [wyoming-faster-whisper](https://github.com/rhasspy/wyoming-faster-whisper) for use with Home Assistant on systems with NVIDIA GPUs. Auto-rebuilt when the upstream rhasspy image changes.

---

## Project context (read this first)

### What we're solving

Home Assistant's voice pipeline (Assist) uses the Wyoming protocol to talk to speech-to-text services. The canonical wyoming-whisper service is published as `rhasspy/wyoming-whisper`. **That image is CPU-only.** It doesn't include CUDA libraries, so `--device cuda` fails at runtime with `Library libcublas.so.12 is not found or cannot be loaded`.

The two existing alternatives both have problems:

1. **`lscr.io/linuxserver/faster-whisper:gpu`** — has CUDA, works fine, but its s6-overlay startup script only consumes a fixed set of env vars (`WHISPER_MODEL`, `WHISPER_BEAM`, `WHISPER_LANG`, `DEBUG`, `LOCAL_ONLY`). Crucially, it does **not** expose `--compute-type`, so you can't enable `int8_float16` quantisation. The run script is at `/etc/s6-overlay/s6-rc.d/svc-whisper/run` and confirms this — adding `--compute-type` requires editing the script inside the image.

2. **Community CUDA forks** (e.g. `slackr31337/wyoming-whisper-gpu`, `mib1185/wyoming-faster-whisper-cuda`) — work but are individual maintainers' projects with the usual sustainability risks.

This repo solves the problem by building our own image: NVIDIA CUDA base + the upstream `wyoming-faster-whisper` Python package from PyPI + `ENTRYPOINT` matching rhasspy's interface. Result: drop-in replacement with full CLI argument access.

### Why auto-rebuild on upstream changes

The `wyoming-faster-whisper` package is updated periodically (bug fixes, new model support, faster-whisper version bumps). We want those updates without manually rebuilding. The watcher workflow checks the rhasspy upstream image digest daily and triggers a rebuild only when it actually changes — no wasted CI minutes, no identical image pushes.

### Why CUDA 12.4

The host has driver 580.x which advertises "CUDA 13.0" support — that's the *maximum*, not a requirement. CUDA 12.x has the broadest library compatibility across the AI ecosystem at the moment (faster-whisper, ctranslate2, vLLM, PyTorch all target 12.x), so the base image is `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`. cuDNN is included because faster-whisper needs it.

### Why GHCR over Docker Hub

GitHub Container Registry (ghcr.io) is integrated with the repo, free for public images, no separate credentials needed (uses `GITHUB_TOKEN`), no pull rate limits for unauthenticated users. Docker Hub would work too but adds friction.

### Tagging strategy

Just `:latest`. This is a single-target homelab project — no need for semantic versioning or multi-architecture matrices. If you want to roll back, GHCR keeps previous image versions and you can pull by digest.

---

## Repository layout

```
wyoming-whisper-cuda/
├── Dockerfile                        # Builds CUDA + wyoming-faster-whisper
├── README.md                         # This file
├── compose.example.yml               # Reference compose for the homelab
└── .github/
    └── workflows/
        ├── build.yml                 # Manual + scheduled rebuild
        └── check-upstream.yml        # Daily digest check, triggers build.yml
```

---

## How the workflows work

### `build.yml`
Triggers on:
- Push to `main` that touches `Dockerfile` or this workflow itself
- Manual dispatch via the Actions tab
- `workflow_call` from the upstream-check workflow

Builds the Dockerfile with Buildx, pushes to `ghcr.io/<owner>/<repo>:latest`. Crucially, it captures the current upstream digest and stores it as a label on the published image:

```
io.upstream.digest=sha256:...
```

This label is the mechanism that lets `check-upstream.yml` know which upstream version we last built against.

### `check-upstream.yml`
Runs daily at 03:17 UTC (odd minute to avoid the cron rush) and on manual dispatch.

Logic:
1. Pull the current digest of `rhasspy/wyoming-whisper:latest`
2. Pull the `io.upstream.digest` label from our last published image
3. Compare them
4. If different (or if our image doesn't exist yet), call `build.yml` via `workflow_call`

The `workflow_call` mechanism is cleaner than triggering a separate event because it inherits permissions and shows up as a single logical run in the Actions UI.

---

## Setup instructions

### 1. Create the repo

Push this directory to a new GitHub repo (public is simplest — GHCR images inherit the repo's visibility unless you change them later).

### 2. First build will trigger automatically

Pushing the `Dockerfile` will fire `build.yml` on its own. Watch the Actions tab. First build takes 5–10 minutes (downloading the CUDA base image is the slow part). Subsequent builds are faster thanks to GHA layer cache.

### 3. Verify the package was published

Repo → Packages tab → you should see `wyoming-whisper-cuda` listed. If you want it pullable without authentication:

- Click the package
- Package settings → "Change visibility" → Public

### 4. Confirm GHCR write access

Sometimes the default `GITHUB_TOKEN` can't write to GHCR until you:

- Repo → Settings → Actions → General → "Workflow permissions" → ensure "Read and write permissions" is selected

If the first build fails with a 403 on push, this is why.

### 5. Update homelab compose file

Replace `YOURNAME` in `compose.example.yml` with your GitHub username (lowercase), copy to your homelab, `docker compose pull && docker compose up -d`.

### 6. Verify it's working

```bash
# Should show --compute-type int8_float16 in args
docker exec faster-whisper ps -ef | grep whisper

# Memory should be ~1.2-1.4 GB instead of 2.2 GB
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

---

## Things to be aware of

### Image size

The built image is roughly 4 GB. That's the cost of carrying CUDA 12 + cuDNN. The rhasspy CPU image is ~1.5 GB; this trades 2.5 GB of disk for GPU acceleration. Acceptable on a homelab; less acceptable for production at scale.

### Auto-pulling on the homelab

GitHub Actions only rebuilds the image. It does not pull on the homelab — Docker Compose doesn't auto-pull. Options:

- **Watchtower** (`containrrr/watchtower`) — classic auto-update tool. Set it to watch `ghcr.io/...` images and pull on a schedule.
- **Diun** (`crazymax/diun`) — notification-only if you prefer manual control.
- **Manual** — `docker compose pull && docker compose up -d` whenever you remember.

Spencer is already running a homelab on Proxmox with various Docker stacks, so picking one of these is a one-time setup.

### Rate limits

Docker Hub has anonymous pull rate limits (100 pulls per 6 hours per IP). The `check-upstream.yml` workflow does one digest inspect per day, well under the limit. If you ever hit it, switch to authenticated pulls by adding Docker Hub credentials as repo secrets.

### CUDA driver compatibility

The image targets CUDA 12.4. Spencer's host has driver 580.x which supports anything up to CUDA 13.0, so this is fine. If running on an older driver, check the [CUDA compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/) — you may need to drop the base image to 12.2 or 12.1.

### CTranslate2 + cuDNN versions

faster-whisper's CUDA support depends on a specific ctranslate2 version, which itself was compiled against a specific cuDNN version. The current `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` base bundles cuDNN 9.x which works with current ctranslate2 (4.7.x). If you ever see "could not load cudnn" errors after a rebuild, this is the most likely cause and the fix is to pin both the base image and the `wyoming-faster-whisper` version.

---

## Working on this with Claude Code

Some context for productive sessions:

### What's intentionally simple

- **Single architecture (amd64).** The host is x86_64; no need for arm64 builds. If that changes (e.g. running on a Jetson), add `platforms: linux/amd64,linux/arm64` to the buildx step, but be aware the CUDA base image tags differ between architectures.
- **Just `:latest`.** Don't add semver tagging unless there's a reason. This is a personal homelab image, not a public release.
- **No CI tests.** The image either builds or it doesn't; runtime testing happens on the homelab. If you want a smoke test, add a step that runs `docker run --rm <image> --help` and checks the exit code — but don't try to test GPU functionality in CI (GitHub runners don't have GPUs).

### What might be worth changing

- **Pin the `wyoming-faster-whisper` version** in the Dockerfile. Currently we install whatever's latest on PyPI at build time, which means a faster-whisper update could break things. Pinning gives reproducibility but loses the auto-update benefit. Trade-off worth discussing.
- **Add a healthcheck** in the Dockerfile (`HEALTHCHECK CMD nc -z localhost 10300 || exit 1`). Useful if running with an orchestrator that respects health status.
- **Multi-stage build** to drop pip cache and apt lists more aggressively. Saves maybe 200 MB on a 4 GB image — probably not worth the complexity.

### What NOT to change

- **Don't switch the base image to `slim` or `alpine`.** CUDA libraries link against glibc and need specific shared library locations. The official `nvidia/cuda` images are the path of least resistance.
- **Don't try to combine this with the rhasspy image as a base.** That was the original approach and it doesn't work — rhasspy is built on Debian slim without CUDA. Use the NVIDIA base + install the package.
- **Don't add `LD_LIBRARY_PATH` overrides.** The `nvidia/cuda` base image sets these correctly. Override only if a specific library load actually fails.
- **Don't modify `check-upstream.yml` to trigger via repository_dispatch or push.** The current `workflow_call` pattern is correct — it inherits permissions cleanly and shows as a single logical run.

### Useful local testing

```bash
# Build locally
docker build -t wyoming-whisper-cuda:test .

# Verify the image starts and shows help
docker run --rm wyoming-whisper-cuda:test --help

# Verify CUDA libraries are present
docker run --rm --entrypoint bash wyoming-whisper-cuda:test -c "find / -name 'libcublas*' 2>/dev/null"

# Run with GPU (requires nvidia-container-toolkit on host)
docker run --rm --gpus all -p 10300:10300 -v $(pwd)/data:/data \
  wyoming-whisper-cuda:test \
  --model tiny-int8 --language en --device cuda \
  --uri tcp://0.0.0.0:10300 --data-dir /data --download-dir /data
```

---

## License

MIT. The Dockerfile and workflows are mine; the underlying `wyoming-faster-whisper`, `faster-whisper`, and `ctranslate2` packages retain their own licenses (MIT and MIT-equivalents).

## Credits

- [rhasspy/wyoming-faster-whisper](https://github.com/rhasspy/wyoming-faster-whisper) — the actual service
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) — the inference library
- [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2) — the runtime that does the GPU work
