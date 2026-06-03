#!/usr/bin/env python3
"""
Reiyoi video runner — RunPod Serverless handler (the "instant" video path).

One job per invocation: RunPod passes the render payload as event["input"]
(the Worker's lib/video-job.ts buildRunnerPayload output). We render it via
comfy_render, upload the MP4 + thumbnail straight to R2, and return only
metadata — RunPod relays that to the Worker's webhook
(/api/video-runner/runpod-callback), which records it on the video_jobs row.

ComfyUI is started by entrypoint.sh before this handler runs; the model
weights live on the RunPod network volume.

Endpoint env vars:
  WORKER_URL, VIDEO_AGENT_SECRET                   — comfy_render's LoRA fetch
  R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY  — R2 S3 credentials
  R2_BUCKET          — target bucket (e.g. reiyoi-images)
  R2_PUBLIC_BASE     — public base URL (e.g. https://images.reiyoi.com)
  VIDEO_R2_PREFIX    — object key prefix (default "video")
"""

import json
import os
import time
import uuid

import boto3
import runpod

import comfy_render

R2_ACCOUNT_ID = os.environ.get("R2_ACCOUNT_ID", "")
R2_ACCESS_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID", "")
R2_SECRET_ACCESS_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "")
R2_BUCKET = os.environ.get("R2_BUCKET", "reiyoi-images")
R2_PUBLIC_BASE = os.environ.get("R2_PUBLIC_BASE", "").rstrip("/")
VIDEO_R2_PREFIX = os.environ.get("VIDEO_R2_PREFIX", "video")


def log(level, msg, **kw):
    rec = {"level": level, "component": "rp_handler", "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), flush=True)


def _r2_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
    )


def _upload(client, key, data, content_type):
    client.put_object(
        Bucket=R2_BUCKET, Key=key, Body=data, ContentType=content_type
    )
    return f"{R2_PUBLIC_BASE}/{key}"


def handler(event):
    """Render one video job and return its R2 location + metadata.

    A raised exception → RunPod marks the job FAILED → the Worker webhook
    fails the video_jobs row. So any failure here just propagates.
    """
    job = (event or {}).get("input") or {}
    job_id = job.get("id")
    log("info", "job received", job_id=job_id, mode=job.get("mode"))

    try:
        video_bytes, thumb_bytes, gen_ms, seed = comfy_render.run_job(job)
    except Exception as e:  # noqa: BLE001
        log("error", "render failed", job_id=job_id, error=str(e))
        raise

    date = time.strftime("%Y-%m-%d")
    stamp = int(time.time())
    uid = uuid.uuid4().hex
    client = _r2_client()

    video_key = f"{VIDEO_R2_PREFIX}/{date}/{stamp}_{uid}.mp4"
    video_url = _upload(client, video_key, video_bytes, "video/mp4")

    thumb_key = None
    thumb_url = None
    if thumb_bytes:
        thumb_key = f"{VIDEO_R2_PREFIX}/thumbs/{date}/{stamp}_{uid}.jpg"
        thumb_url = _upload(client, thumb_key, thumb_bytes, "image/jpeg")

    log("info", "job completed", job_id=job_id, gen_ms=gen_ms,
        bytes=len(video_bytes))
    return {
        "r2_key": video_key,
        "r2_url": video_url,
        "thumbnail_key": thumb_key,
        "thumbnail_url": thumb_url,
        "file_size_bytes": len(video_bytes),
        "generation_time_ms": gen_ms,
        "seed": seed,
    }


if __name__ == "__main__":
    # ComfyUI is launched by entrypoint.sh — wait for it before serving.
    comfy_render.wait_for_comfy()
    log("info", "handler ready")
    runpod.serverless.start({"handler": handler})
