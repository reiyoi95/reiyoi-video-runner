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

  Result upload — pick ONE of the two storage backends below. If OSS_* is
  set the handler writes to Aliyun OSS (used when running on AutoDL,
  Aliyun ACK, or any other China-region GPU host where reaching R2 is
  slow); otherwise it writes to R2.

  R2 (default):
    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY  — R2 S3 credentials
    R2_BUCKET          — target bucket (e.g. reiyoi-images)
    R2_PUBLIC_BASE     — public base URL (e.g. https://images.reiyoi.com)

  Aliyun OSS (optional override):
    OSS_ENDPOINT       — endpoint host (e.g. oss-cn-hangzhou.aliyuncs.com)
    OSS_BUCKET         — bucket name
    OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET  — RAM access keys
    OSS_PUBLIC_HOST    — optional CDN host for public URLs

  Common:
    VIDEO_R2_PREFIX    — object key prefix (default "video"); reused as
                         the OSS key prefix too — the Worker copies
                         OSS → R2 on the result callback and preserves
                         the key, so the same prefix means one less
                         translation.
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

OSS_ENDPOINT = os.environ.get("OSS_ENDPOINT", "").strip()
OSS_BUCKET = os.environ.get("OSS_BUCKET", "").strip()
OSS_ACCESS_KEY_ID = os.environ.get("OSS_ACCESS_KEY_ID", "").strip()
OSS_ACCESS_KEY_SECRET = os.environ.get("OSS_ACCESS_KEY_SECRET", "").strip()
OSS_PUBLIC_HOST = os.environ.get("OSS_PUBLIC_HOST", "").strip().rstrip("/")

VIDEO_R2_PREFIX = os.environ.get("VIDEO_R2_PREFIX", "video")


def _oss_enabled():
    """OSS path activates iff all four required vars are present. Same
    contract as the Worker's bindings.OSS_* — keep them in sync."""
    return bool(
        OSS_ENDPOINT and OSS_BUCKET and OSS_ACCESS_KEY_ID and OSS_ACCESS_KEY_SECRET
    )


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


def _oss_client():
    """boto3-S3 against Aliyun OSS — same S3 wire protocol, different host.
    SigV4 region for OSS is the leading segment of the endpoint
    (e.g. "oss-cn-hangzhou" for endpoint "oss-cn-hangzhou.aliyuncs.com")."""
    region = OSS_ENDPOINT.replace(".aliyuncs.com", "")
    return boto3.client(
        "s3",
        endpoint_url=f"https://{OSS_ENDPOINT}",
        aws_access_key_id=OSS_ACCESS_KEY_ID,
        aws_secret_access_key=OSS_ACCESS_KEY_SECRET,
        region_name=region,
    )


def _r2_upload(client, key, data, content_type):
    client.put_object(
        Bucket=R2_BUCKET, Key=key, Body=data, ContentType=content_type
    )
    return f"{R2_PUBLIC_BASE}/{key}"


def _oss_upload(client, key, data, content_type):
    client.put_object(
        Bucket=OSS_BUCKET, Key=key, Body=data, ContentType=content_type
    )
    host = OSS_PUBLIC_HOST or f"{OSS_BUCKET}.{OSS_ENDPOINT}"
    return f"https://{host}/{key}"


def handler(event):
    """Render one video job and return its storage location + metadata.

    On R2: returns r2_key + r2_url — the Worker's RunPod callback writes
    those directly onto the video_jobs row.
    On OSS: returns oss_key + oss_url (+ a hint indicating OSS). The
    Worker callback detects oss_* fields and republishes the object
    from OSS to R2 via copyOssResultToR2 before completing the row.
    Means the user-facing CDN is always R2 regardless of where the
    runner uploaded to.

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
    video_key = f"{VIDEO_R2_PREFIX}/{date}/{stamp}_{uid}.mp4"
    thumb_key = (
        f"{VIDEO_R2_PREFIX}/thumbs/{date}/{stamp}_{uid}.jpg" if thumb_bytes else None
    )

    if _oss_enabled():
        client = _oss_client()
        video_url = _oss_upload(client, video_key, video_bytes, "video/mp4")
        thumb_url = (
            _oss_upload(client, thumb_key, thumb_bytes, "image/jpeg")
            if thumb_bytes else None
        )
        log(
            "info",
            "job completed (OSS)",
            job_id=job_id,
            gen_ms=gen_ms,
            bytes=len(video_bytes),
        )
        return {
            # The Worker's RunPod callback handler recognises oss_* and
            # republishes to R2 — see workers/src/lib/autodl-dispatch.ts
            # `copyOssResultToR2`.
            "oss_key": video_key,
            "oss_url": video_url,
            "thumbnail_oss_key": thumb_key,
            "thumbnail_oss_url": thumb_url,
            "file_size_bytes": len(video_bytes),
            "generation_time_ms": gen_ms,
            "seed": seed,
        }

    # R2 (default).
    client = _r2_client()
    video_url = _r2_upload(client, video_key, video_bytes, "video/mp4")
    thumb_url = (
        _r2_upload(client, thumb_key, thumb_bytes, "image/jpeg")
        if thumb_bytes else None
    )
    log(
        "info",
        "job completed (R2)",
        job_id=job_id,
        gen_ms=gen_ms,
        bytes=len(video_bytes),
    )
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
