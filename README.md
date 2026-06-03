# reiyoi-video-runner

ComfyUI + Wan 2.2 dual-expert video diffusion + a polling agent, packaged
as a Docker image for serverless / on-rented-GPU video generation.

This repo is the **public build context** — the source files a build
service needs to clone in order to assemble the container image. The
runtime image is published to
[`ghcr.io/reiyoi95/reiyoi-video-runner:latest`](https://github.com/reiyoi95/reiyoi-video-runner/pkgs/container/reiyoi-video-runner).

> **This repo is auto-regenerated** from a private monorepo by
> `scripts/sync-public-runner.sh`. Do not edit files here directly —
> changes will be overwritten on the next sync.

## What this image does

Two operating modes share one image, picked via the `RUNNER_MODE`
environment variable:

- **`RUNNER_MODE=runpod`** — runs `rp_handler.py` against the RunPod
  Serverless SDK. RunPod's queue routes one job per container
  invocation, returning the rendered video to the caller.
- **`RUNNER_MODE=agent`** (default) — runs `agent.py` which long-polls a
  configured Worker (`WORKER_URL`) for queued jobs, renders each one
  locally, and POSTs the result back. Used for on-rented-GPU
  deployments where the GPU box is the worker (GCE, AutoDL, Vast,
  etc.).

Both modes share the same diffusion pipeline (`comfy_render.py`) and
the same fallback workflows (`workflows/`).

## Image contents

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) — diffusion engine
- [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) — MP4 output node
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) — GGUF-quantised loader (needed for Q5_K_M Wan 2.2 weights)
- `agent.py`, `rp_handler.py`, `comfy_render.py` — runner code
- `workflows/` — fallback ComfyUI API-format workflows (used when the
  Worker has no dashboard-uploaded override)
- `models.txt` — Wan 2.2 weight manifest. **Weights are NOT baked into
  the image**; `entrypoint.sh` downloads them on first boot from the R2
  mirror listed in the manifest, with HuggingFace fallback.

## Building

    docker build -t reiyoi-video-runner:dev .

The build is ~5 GB (ComfyUI + Python deps). Weights add another
~30-50 GB at runtime, fetched into a mounted volume on first boot.

## Runtime configuration

| Env var | Required | Default | Notes |
|---|---|---|---|
| `RUNNER_MODE` | no | `agent` | `runpod` for serverless, `agent` for polling. |
| `WORKER_URL` | yes (agent mode) | — | Base URL of the dispatch Worker, e.g. `https://api.example.com`. |
| `VIDEO_AGENT_SECRET` | yes | — | Shared HMAC token sent as `X-Video-Secret`. |
| `BATCH_ID` | yes (agent mode) | — | The batch this worker is claiming jobs for. |
| `R2_MODELS_BASE` | no | baked default | HTTPS prefix for model downloads (overrides `models.txt` URLs). |
| `IDLE_SHUTDOWN_SEC` | no | 120 | Agent exits after this many idle seconds (autoscaler will recycle the container). |

## License

See [LICENSE.md](./LICENSE.md). All rights reserved. Source is published
for the limited purpose of cloud build services assembling the image.
