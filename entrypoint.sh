#!/usr/bin/env bash
# Reiyoi video runner container entrypoint.
#
# Mode is RUNNER_MODE (default "vast"):
#   vast    — download weights locally, start ComfyUI, run the batch agent
#             (agent.py drains the Vast.ai job queue, then exits).
#   runpod  — weights on the RunPod network volume; start ComfyUI, run the
#             Serverless handler (rp_handler.py, one job per invocation).
#   stage   — download the weights onto the RunPod network volume and exit.
#             Run the image once as a temp pod in this mode to pre-populate
#             the volume before creating the Serverless endpoint.
#
# Weights are NOT baked into the image — models.txt lists them; they are
# pulled from the R2 mirror (R2_MODELS_BASE) with a HuggingFace fallback.
set -u

RUNNER_MODE="${RUNNER_MODE:-vast}"
MANIFEST=/app/models.txt
R2_MODELS_BASE="${R2_MODELS_BASE:-}"

elog() { echo "{\"level\":\"$1\",\"component\":\"entrypoint\",\"msg\":\"$2\"}"; }

# In runpod/stage modes the weights live on the persistent network volume so
# they survive worker scale-to-zero. Point ComfyUI's models dir at it.
case "${RUNNER_MODE}" in
  runpod|stage)
    MODELS_ROOT="${RUNPOD_VOLUME_PATH:-/runpod-volume}/models"
    mkdir -p "${MODELS_ROOT}"
    if [ ! -L /app/ComfyUI/models ]; then
      rm -rf /app/ComfyUI/models
      ln -s "${MODELS_ROOT}" /app/ComfyUI/models
    fi
    ;;
  *)
    MODELS_ROOT=/app/ComfyUI/models
    ;;
esac

fetch() {  # <dir> <filename> <url>
  aria2c -x16 -s16 -k1M --file-allocation=none \
    --continue=true --allow-overwrite=true --auto-file-renaming=false \
    --retry-wait=5 --max-tries=5 \
    -d "$1" -o "$2" "$3"
}

# --- 1. Fetch model weights -------------------------------------------------
if [ -f "${MANIFEST}" ]; then
  elog info "ensuring model weights (mode=${RUNNER_MODE})"
  while read -r subdir filename url; do
    case "${subdir}" in ''|'#'*) continue ;; esac
    dest="${MODELS_ROOT}/${subdir}"
    mkdir -p "${dest}"
    # Skip only a *complete* download: present, non-empty, no .aria2 control.
    if [ -s "${dest}/${filename}" ] && [ ! -e "${dest}/${filename}.aria2" ]; then
      elog info "already present: ${subdir}/${filename}"
      continue
    fi
    fetched=
    if [ -n "${R2_MODELS_BASE}" ]; then
      elog info "fetching ${subdir}/${filename} (R2 mirror)"
      if fetch "${dest}" "${filename}" \
           "${R2_MODELS_BASE}/${subdir}/${filename}"; then
        fetched=1
      else
        elog warn "R2 miss for ${filename} — falling back to HuggingFace"
      fi
    fi
    if [ -z "${fetched}" ]; then
      elog info "fetching ${subdir}/${filename} (HuggingFace)"
      if ! fetch "${dest}" "${filename}" "${url}"; then
        elog error "download failed: ${subdir}/${filename}"
        exit 1
      fi
    fi
  done < "${MANIFEST}"
  elog info "all model weights ready"
else
  elog warn "no models.txt found"
fi

# stage mode just primes the volume — done.
if [ "${RUNNER_MODE}" = "stage" ]; then
  elog info "stage complete — model weights are on the volume"
  exit 0
fi

# --- 2. ComfyUI -------------------------------------------------------------
elog info "starting ComfyUI"
cd /app/ComfyUI
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &
COMFY_PID=$!

# --- 3. Runner --------------------------------------------------------------
cd /app
if [ "${RUNNER_MODE}" = "runpod" ]; then
  # RunPod Serverless: rp_handler.py blocks in runpod.serverless.start().
  python rp_handler.py
  RC=$?
else
  # Vast.ai batch: agent.py drains the queue, then exits.
  python agent.py
  RC=$?
fi

echo "{\"level\":\"info\",\"component\":\"entrypoint\",\"msg\":\"runner exited\",\"rc\":${RC}}"
kill "${COMFY_PID}" 2>/dev/null || true
exit "${RC}"
