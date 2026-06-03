#!/usr/bin/env python3
"""
Reiyoi video runner — the on-box agent for a single Wan2.2 batch (Vast.ai).

Lifecycle (one batch):
  - claim a queued job from the Worker
  - run it through the local ComfyUI server (see comfy_render.py)
  - upload the resulting MP4 (+ a thumbnail) back to the Worker
  - heartbeat; once the queue stays empty for IDLE_SHUTDOWN_SEC, tell the
    Worker the batch is done (it destroys this instance) and exit.

Talks to:
  - the Worker : $WORKER_URL/api/video-runner/*   (auth: X-Video-Secret header)
  - ComfyUI    : http://127.0.0.1:8188            (local, started by entrypoint)

All config comes from env vars set by the dispatcher when it rents the box:
  WORKER_URL, VIDEO_AGENT_SECRET, BATCH_ID, IDLE_SHUTDOWN_SEC
  (legacy IDLE_SHUTDOWN_MIN is accepted as a fallback)

This is the Vast.ai (batch) runner. The RunPod (instant) path uses
rp_handler.py instead; both share the ComfyUI render core in comfy_render.py.

The agent never holds the Vast.ai API key — the Worker owns instance teardown.
"""

import base64
import json
import os
import sys
import time

import requests

from comfy_render import run_job, wait_for_comfy

WORKER_URL = os.environ.get("WORKER_URL", "").rstrip("/")
AGENT_SECRET = os.environ.get("VIDEO_AGENT_SECRET", "")
BATCH_ID = int(os.environ.get("BATCH_ID", "0") or "0")

_sec_env = os.environ.get("IDLE_SHUTDOWN_SEC")
if _sec_env:
    IDLE_SHUTDOWN_SEC = float(_sec_env)
else:
    IDLE_SHUTDOWN_SEC = float(os.environ.get("IDLE_SHUTDOWN_MIN", "2") or "2") * 60

POLL_INTERVAL = 10            # seconds between claim attempts while idle
MAX_CLAIM_FAILURES = 30       # give up the batch after this many failed claims


def log(level, msg, **kw):
    rec = {
        "level": level,
        "component": "video_agent",
        "batch_id": BATCH_ID,
        "msg": msg,
    }
    rec.update(kw)
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------------
# Worker API
# ---------------------------------------------------------------------------
def worker_post(path, payload, retries=4, timeout=120):
    url = f"{WORKER_URL}/api/video-runner/{path}"
    headers = {"X-Video-Secret": AGENT_SECRET, "Content-Type": "application/json"}
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            # A non-429 4xx won't fix itself on retry — surface it.
            if 400 <= r.status_code < 500 and r.status_code != 429:
                raise RuntimeError(
                    f"{path} -> HTTP {r.status_code}: {r.text[:200]}"
                )
            last = RuntimeError(f"{path} -> HTTP {r.status_code}")
        except requests.RequestException as e:
            last = e
        time.sleep(min(30, 3 * (attempt + 1)))
    raise last or RuntimeError(f"{path} failed")


def claim():
    return worker_post("claim", {"batch_id": BATCH_ID}).get("job")


def complete(job, video_bytes, thumb_bytes, gen_ms, seed):
    payload = {
        "batch_id": BATCH_ID,
        "job_id": job["id"],
        "video_base64": base64.b64encode(video_bytes).decode("ascii"),
        "generation_time_ms": gen_ms,
        "seed": seed,
    }
    if thumb_bytes:
        payload["thumbnail_base64"] = base64.b64encode(thumb_bytes).decode("ascii")
    worker_post("complete", payload, timeout=600)


def fail(job, error):
    try:
        worker_post(
            "fail",
            {"batch_id": BATCH_ID, "job_id": job["id"], "error": str(error)[:900]},
        )
    except Exception as e:  # noqa: BLE001
        log("error", "could not report job failure", error=str(e))


def heartbeat():
    try:
        worker_post("heartbeat", {"batch_id": BATCH_ID})
    except Exception as e:  # noqa: BLE001
        log("warn", "heartbeat failed", error=str(e))


def batch_complete():
    try:
        worker_post("batch-complete", {"batch_id": BATCH_ID})
    except Exception as e:  # noqa: BLE001
        # Not fatal: the Worker watchdog will destroy this instance once the
        # heartbeat goes stale.
        log("error", "batch-complete call failed", error=str(e))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    if not WORKER_URL or not AGENT_SECRET or not BATCH_ID:
        log("error", "missing env: WORKER_URL / VIDEO_AGENT_SECRET / BATCH_ID")
        sys.exit(1)

    log("info", "agent starting", idle_shutdown_sec=IDLE_SHUTDOWN_SEC)
    wait_for_comfy()

    idle_deadline = time.time() + IDLE_SHUTDOWN_SEC
    claim_failures = 0
    processed = 0

    while True:
        try:
            job = claim()
            claim_failures = 0
        except Exception as e:  # noqa: BLE001
            claim_failures += 1
            log("error", "claim failed", error=str(e), consecutive=claim_failures)
            if claim_failures >= MAX_CLAIM_FAILURES:
                log("error", "too many claim failures — ending batch")
                break
            time.sleep(POLL_INTERVAL)
            continue

        if not job:
            if time.time() >= idle_deadline:
                log("info", "idle window elapsed — ending batch", processed=processed)
                break
            heartbeat()
            time.sleep(POLL_INTERVAL)
            continue

        # Work in hand — reset the idle timer.
        idle_deadline = time.time() + IDLE_SHUTDOWN_SEC
        job_id = job.get("id")
        log("info", "job claimed", job_id=job_id, mode=job.get("mode"))
        try:
            video_bytes, thumb_bytes, gen_ms, seed = run_job(job)
            complete(job, video_bytes, thumb_bytes, gen_ms, seed)
            processed += 1
            log("info", "job completed", job_id=job_id, gen_ms=gen_ms)
        except Exception as e:  # noqa: BLE001
            log("error", "job failed", job_id=job_id, error=str(e))
            fail(job, e)
        heartbeat()

    batch_complete()
    log("info", "agent exiting", processed=processed)


if __name__ == "__main__":
    main()
