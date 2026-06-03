# Reiyoi video runner — ComfyUI + Wan2.2 + the batch agent.
#
# This image is small (~5 GB): ComfyUI, the custom nodes, the agent and the
# model manifest only. The Wan2.2 weights are NOT baked in — they are listed
# in models.txt and downloaded onto the GPU box at boot by entrypoint.sh.
#
# Built + pushed by CI — .github/workflows/build-video-runner.yml (manual
# trigger). The pushed tag is what goes in the admin video config as
# `docker_image`. See README.md.

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg wget aria2 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- ComfyUI -----------------------------------------------------------------
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /app/ComfyUI
RUN pip install --no-cache-dir -r /app/ComfyUI/requirements.txt
# requests — runner HTTP; runpod — Serverless handler SDK; boto3 — R2 upload.
RUN pip install --no-cache-dir requests runpod boto3

# --- Custom nodes ------------------------------------------------------------
# VideoHelperSuite — the "Video Combine" node that writes the MP4 output.
RUN git clone --depth 1 \
      https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
      /app/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite && \
    pip install --no-cache-dir \
      -r /app/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt
# GGUF loader — only needed if you run quantised (GGUF) Wan2.2 weights.
RUN git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git \
      /app/ComfyUI/custom_nodes/ComfyUI-GGUF && \
    pip install --no-cache-dir \
      -r /app/ComfyUI/custom_nodes/ComfyUI-GGUF/requirements.txt || true

# --- Models ------------------------------------------------------------------
# Model weights are NOT baked into the image — that would make it ~60 GB and
# slow/fragile to build. Instead models.txt lists the Wan2.2 weights and
# entrypoint.sh downloads them into /app/ComfyUI/models/ on the GPU box at
# boot. To change the model set or quant, edit models.txt — no Dockerfile
# change needed (then re-run the CI build to ship the updated manifest).

# --- Runners + workflows + model manifest ------------------------------------
COPY workflows/ /app/workflows/
COPY models.txt /app/models.txt
COPY comfy_render.py /app/comfy_render.py
COPY agent.py /app/agent.py
COPY rp_handler.py /app/rp_handler.py
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENV WORKFLOW_DIR=/app/workflows
ENV COMFY_URL=http://127.0.0.1:8188
# R2 mirror for the model weights — entrypoint.sh pulls from here first and
# falls back to the HuggingFace URLs in models.txt. Populated by the
# "Stage Models to R2" workflow.
ENV R2_MODELS_BASE=https://images.reiyoi.com/video-models

ENTRYPOINT ["/app/entrypoint.sh"]
