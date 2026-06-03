#!/usr/bin/env python3
"""
Shared ComfyUI render core for the Reiyoi video runner.

Both runner modes import this:
  - agent.py      — the Vast.ai batch agent (claims jobs from the Worker queue)
  - rp_handler.py — the RunPod Serverless handler (one job per invocation)

A "job" here is the render payload the Worker builds (see the Worker's
lib/video-job.ts buildRunnerPayload): a dict with mode, prompt, negative_prompt,
resolution, duration_seconds, fps, seed, params_json, source_image_url and the
resolved ComfyUI workflow. run_job(job) renders it through the local ComfyUI
server and returns (mp4_bytes, thumbnail_bytes, generation_ms, seed).
"""

import io
import json
import os
import subprocess
import tempfile
import time
import uuid

import requests

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
WORKFLOW_DIR = os.environ.get("WORKFLOW_DIR", "/app/workflows")
COMFY_LORA_DIR = os.environ.get("COMFY_LORA_DIR", "/app/ComfyUI/models/loras")
WORKER_URL = os.environ.get("WORKER_URL", "").rstrip("/")
AGENT_SECRET = os.environ.get("VIDEO_AGENT_SECRET", "")

COMFY_RENDER_TIMEOUT = 1800   # max seconds to wait for one render
COMFY_BOOT_TIMEOUT = 1200     # max seconds to wait for ComfyUI to come up

# Named resolution presets. Anything else is parsed as "WxH" below.
# Wan2.2's native training tiers are 480p (832x480) and 720p (1280x720) plus
# their 9:16 portraits; non-native ratios still render but quality decays as
# the ratio drifts from 16:9 / 9:16.
RESOLUTION_PRESETS = {
    "480p": (832, 480),
    "720p": (1280, 720),
    "480p_portrait": (480, 832),
    "720p_portrait": (720, 1280),
}

# Hard limits to keep VRAM bounded and avoid runaway latent sizes.
_RES_MIN = 256
_RES_MAX = 1536


def parse_resolution(value):
    """Resolve a job's resolution field into a (width, height) tuple.

    Accepts named presets ("720p", "480p_portrait") or explicit "WxH" / "WIDTHxHEIGHT"
    strings (case-insensitive 'x'). Returns the 720p default when the value
    is missing, unparseable, or outside the allowed range.

    Width and height are clamped to multiples of 16 — Wan2.2's DiT/VAE wants
    16-divisible dimensions, and silently rounding here matches what ComfyUI
    does anyway, with a log line so a typo is at least visible.
    """
    default = RESOLUTION_PRESETS["720p"]
    if not value:
        return default
    v = str(value).strip().lower()
    if v in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[v]
    # "WxH" form — accept "1280x720", "1280X720", "1280*720".
    for sep in ("x", "*"):
        if sep in v:
            parts = v.split(sep, 1)
            try:
                w = int(parts[0].strip())
                h = int(parts[1].strip())
            except (ValueError, IndexError):
                break
            if not (_RES_MIN <= w <= _RES_MAX and _RES_MIN <= h <= _RES_MAX):
                log("warn", "resolution out of range, using default", value=value)
                return default
            # Round to nearest multiple of 16, keeping at least _RES_MIN.
            w16 = max(_RES_MIN, (w // 16) * 16)
            h16 = max(_RES_MIN, (h // 16) * 16)
            if (w16, h16) != (w, h):
                log(
                    "info",
                    "resolution rounded to 16-divisible",
                    requested=f"{w}x{h}",
                    used=f"{w16}x{h16}",
                )
            return (w16, h16)
    log("warn", "unknown resolution, using 720p default", value=value)
    return default


def log(level, msg, **kw):
    rec = {"level": level, "component": "comfy_render", "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------------
# ComfyUI
# ---------------------------------------------------------------------------
def wait_for_comfy():
    deadline = time.time() + COMFY_BOOT_TIMEOUT
    while time.time() < deadline:
        try:
            if requests.get(f"{COMFY_URL}/system_stats", timeout=10).status_code == 200:
                log("info", "ComfyUI is up")
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError("ComfyUI did not become ready within COMFY_BOOT_TIMEOUT")


def upload_image_to_comfy(image_url):
    img = requests.get(image_url, timeout=120)
    img.raise_for_status()
    name = f"src_{uuid.uuid4().hex}.png"
    files = {"image": (name, io.BytesIO(img.content), "application/octet-stream")}
    r = requests.post(
        f"{COMFY_URL}/upload/image",
        files=files,
        data={"overwrite": "true"},
        timeout=120,
    )
    r.raise_for_status()
    return r.json().get("name", name)


def frame_count(duration_seconds, fps):
    raw = max(1, int(round(float(duration_seconds) * float(fps))))
    # Wan2.2's temporal VAE wants a 4n+1 frame count.
    n = round((raw - 1) / 4)
    return max(5, int(n) * 4 + 1)


def get_workflow_text(job):
    """Workflow JSON text for a job: the workflow the Worker resolved for it
    (the per-job choice, else the active workflow for the mode), or the
    image-baked fallback file when none is managed."""
    managed = job.get("workflow")
    if managed is not None:
        return json.dumps(managed)
    mode = job["mode"]
    log("info", "no managed workflow — using the image-baked template")
    path = os.path.join(WORKFLOW_DIR, f"{mode}.json")
    if not os.path.exists(path):
        raise RuntimeError(f"no managed workflow and no baked template at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# LoRA slot
# ---------------------------------------------------------------------------
def ensure_lora(lora):
    """Download an uploaded LoRA onto the box (cached). Returns its filename.

    Two source paths, in priority order:
      1. lora["url"] — if the dispatcher (Worker) pre-mirrored this LoRA to
         a CDN closer to the runner (e.g. Aliyun OSS for AutoDL workers in
         China), the Worker will set this field on the job payload. We
         fetch from there directly without the X-Video-Secret header
         (OSS URLs are either public-read or pre-signed).
      2. Worker proxy — fallback for any LoRA missing a `url` field, e.g.
         the legacy on-box GCE path and RunPod-default jobs. Hits the
         Worker which streams from R2_PRIVATE with the shared-secret
         auth.

    Cached on the box once downloaded — subsequent jobs in the same
    batch / serverless warm-window reuse the file.
    """
    filename = lora["filename"]
    dest = os.path.join(COMFY_LORA_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return filename  # already downloaded earlier
    os.makedirs(COMFY_LORA_DIR, exist_ok=True)
    url = lora.get("url")
    if url:
        log(
            "info",
            "downloading LoRA from dispatcher-supplied URL",
            lora_id=lora.get("id"),
            filename=filename,
            via="oss" if "aliyuncs" in url else "url",
        )
        r = requests.get(url, timeout=600, stream=True)
    else:
        log(
            "info",
            "downloading LoRA via Worker proxy",
            lora_id=lora.get("id"),
            filename=filename,
        )
        r = requests.get(
            f"{WORKER_URL}/api/video-runner/lora/{lora['id']}",
            headers={"X-Video-Secret": AGENT_SECRET},
            timeout=600,
            stream=True,
        )
    r.raise_for_status()
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)
    os.replace(tmp, dest)
    return filename


def bypass_node(workflow, node_id):
    """Remove a LoRA-loader node, rewiring consumers straight to its inputs.

    LoraLoader          : out 0 = MODEL -> input 'model', out 1 = CLIP -> 'clip'.
    LoraLoaderModelOnly : out 0 = MODEL -> input 'model'.
    """
    inputs = workflow.get(node_id, {}).get("inputs", {})
    passthrough = {}
    if "model" in inputs:
        passthrough[0] = inputs["model"]
    if "clip" in inputs:
        passthrough[1] = inputs["clip"]
    for other in workflow.values():
        if not isinstance(other, dict):
            continue
        oi = other.get("inputs", {})
        for key, link in list(oi.items()):
            if (
                isinstance(link, list)
                and len(link) == 2
                and str(link[0]) == str(node_id)
                and link[1] in passthrough
            ):
                oi[key] = passthrough[link[1]]
    workflow.pop(node_id, None)
    return workflow


def allocate_node_id(workflow):
    """Pick a numeric node id (as a string) that doesn't collide."""
    seen = set()
    for k in workflow.keys():
        try:
            seen.add(int(k))
        except (TypeError, ValueError):
            pass
    nxt = (max(seen) if seen else 0) + 1
    while str(nxt) in workflow:
        nxt += 1
    return str(nxt)


def _set_lora_strength(node_inputs, strength):
    s = float(strength)
    if "strength_model" in node_inputs:
        node_inputs["strength_model"] = s
    if "strength_clip" in node_inputs:
        node_inputs["strength_clip"] = s


def expand_lora_chain(workflow, anchor_id, loras):
    """Materialise a list of LoRAs at the position held by `anchor_id`.

    The anchor is a single LoraLoaderModelOnly (or LoraLoader) node already
    wired in the graph at the spot where LoRAs should land. For each LoRA in
    `loras`, the anchor is duplicated and the duplicates are chained in series
    (MODEL out of clone N → MODEL in of clone N+1). Downstream consumers of
    the anchor's outputs are rewired to the LAST clone so the rest of the
    graph sees the full stack.

    Special cases:
      - `loras == []`       → bypass the anchor entirely (no LoRA applied).
      - `len(loras) == 1`   → fill the anchor in place, no new nodes.
    """
    if not loras:
        bypass_node(workflow, anchor_id)
        return

    # Download all files upfront so a partial chain isn't left if one fails.
    for l in loras:
        ensure_lora(l)

    anchor = workflow[anchor_id]
    anchor_inputs = anchor.get("inputs", {})
    anchor_class = anchor.get("class_type", "LoraLoaderModelOnly")

    # Fill anchor in place with the FIRST LoRA. Its model/clip inputs already
    # point at the correct upstream — leave those untouched.
    first = loras[0]
    new_inputs = dict(anchor_inputs)
    new_inputs["lora_name"] = first["filename"]
    _set_lora_strength(new_inputs, first.get("strength", 1.0))
    workflow[anchor_id]["inputs"] = new_inputs

    # For each remaining LoRA, allocate a new node and chain it after the
    # previous one. The first clone's "model" input becomes [anchor_id, 0].
    prev_id = anchor_id
    new_ids = []
    for lora in loras[1:]:
        nid = allocate_node_id(workflow)
        node_inputs = {"lora_name": lora["filename"]}
        # MODEL link — output 0 of the previous chain node.
        node_inputs["model"] = [str(prev_id), 0]
        # CLIP link — output 1 — only if the anchor had a clip input
        # (LoraLoader, not LoraLoaderModelOnly).
        if "clip" in anchor_inputs:
            node_inputs["clip"] = [str(prev_id), 1]
        # Copy any other inputs (strength fields, etc.) from the anchor as
        # defaults, then overwrite strength with this LoRA's value.
        for k, v in anchor_inputs.items():
            if k in ("lora_name", "model", "clip"):
                continue
            node_inputs[k] = v
        _set_lora_strength(node_inputs, lora.get("strength", 1.0))
        workflow[nid] = {
            "inputs": node_inputs,
            "class_type": anchor_class,
            "_meta": {"title": f"LoRA chain +{len(new_ids) + 1}"},
        }
        prev_id = nid
        new_ids.append(nid)

    if not new_ids:
        return  # only one LoRA → anchor filled in place, no rewire needed.

    # Rewire downstream consumers: any link pointing at [anchor_id, slot] now
    # points at [last_id, slot]. Skip the freshly-inserted chain nodes (they
    # correctly point at their immediate predecessor).
    last_id = prev_id
    skip = {anchor_id, *new_ids}
    for other_id, other in workflow.items():
        if other_id in skip or not isinstance(other, dict):
            continue
        oi = other.get("inputs", {})
        for key, link in list(oi.items()):
            if (
                isinstance(link, list)
                and len(link) == 2
                and str(link[0]) == str(anchor_id)
            ):
                oi[key] = [str(last_id), link[1]]


def apply_lora(workflow, job):
    """Resolve LoRA slot(s) in the workflow.

    Three placeholder conventions are honoured (mix-and-match is fine):

      __LORA_HIGH__   anchor LoraLoaderModelOnly on the HIGH-noise expert
                      chain. Receives every entry in params_json.loras whose
                      `noise_pass` is 'high' or 'both'.
      __LORA_LOW__    same idea on the LOW-noise expert chain. Receives every
                      entry whose `noise_pass` is 'low' or 'both'.
      __LORA__        legacy single-LoRA placeholder. Fed by params_json.lora
                      (the singleton shape) for back-compat with workflows /
                      job submissions that pre-date multi-LoRA. If the job
                      sent a multi-LoRA list and the workflow only has the
                      legacy slot, the FIRST list entry is used and a warning
                      is logged.

    Empty slots are bypassed via bypass_node so the workflow runs end-to-end
    even when zero LoRAs land in a pass.
    """
    pj = {}
    try:
        pj = json.loads(job.get("params_json") or "{}") or {}
    except Exception:  # noqa: BLE001
        pj = {}

    loras = pj.get("loras") if isinstance(pj.get("loras"), list) else None
    legacy_lora = pj.get("lora")

    anchors = {}  # placeholder name -> node id
    for nid, node in workflow.items():
        if not isinstance(node, dict):
            continue
        name = node.get("inputs", {}).get("lora_name")
        if name in ("__LORA__", "__LORA_HIGH__", "__LORA_LOW__"):
            anchors[name] = nid

    has_multi = "__LORA_HIGH__" in anchors or "__LORA_LOW__" in anchors

    # Legacy single-slot path. If multi-slot anchors are ALSO present we
    # treat the workflow as multi-LoRA and bypass the legacy slot so it
    # doesn't double-apply.
    if "__LORA__" in anchors:
        if has_multi:
            log("info", "workflow has both __LORA__ and multi-LoRA anchors — "
                "bypassing legacy __LORA__ slot")
            bypass_node(workflow, anchors["__LORA__"])
        else:
            single = legacy_lora
            if not single and loras:
                log("warn", "workflow has only __LORA__ but job sent multi-LoRA "
                    "loras_json — using the first list entry only")
                single = loras[0] if loras else None
            if single and single.get("filename"):
                ensure_lora(single)
                ni = workflow[anchors["__LORA__"]]["inputs"]
                ni["lora_name"] = single["filename"]
                _set_lora_strength(ni, single.get("strength", 1.0))
            else:
                bypass_node(workflow, anchors["__LORA__"])

    # Multi-slot path.
    if has_multi:
        # Build the list — fall back to wrapping legacy_lora as a single-entry
        # list so the legacy admin-video singleton path still works when the
        # workflow uses the new placeholders.
        source = loras
        if source is None and legacy_lora and legacy_lora.get("filename"):
            source = [{**legacy_lora, "noise_pass": "both"}]
        source = source or []

        high_loras, low_loras = [], []
        for l in source:
            if not isinstance(l, dict) or not l.get("filename"):
                continue
            np = (l.get("noise_pass") or "both").lower()
            if np in ("high", "both"):
                high_loras.append(l)
            if np in ("low", "both"):
                low_loras.append(l)

        if "__LORA_HIGH__" in anchors:
            expand_lora_chain(workflow, anchors["__LORA_HIGH__"], high_loras)
        elif high_loras:
            log("warn", "job has HIGH-pass LoRAs but workflow has no "
                "__LORA_HIGH__ anchor — they will be skipped",
                count=len(high_loras))
        if "__LORA_LOW__" in anchors:
            expand_lora_chain(workflow, anchors["__LORA_LOW__"], low_loras)
        elif low_loras:
            log("warn", "job has LOW-pass LoRAs but workflow has no "
                "__LORA_LOW__ anchor — they will be skipped",
                count=len(low_loras))

    elif "__LORA__" not in anchors:
        # No anchors at all. Surface a warning if the job sent any LoRAs so a
        # silent mismatch isn't mistaken for "the LoRA worked but did nothing".
        if loras or legacy_lora:
            log("warn", "job carries LoRA selection but workflow has no LoRA "
                "anchor — selection ignored")

    return workflow


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def build_workflow(job):
    """Build the ComfyUI prompt graph for a job.

    Loads the resolved workflow, substitutes the quoted __TOKEN__ placeholders,
    then resolves the optional LoRA slot. Returns (workflow_dict, seed).
    """
    mode = job["mode"]
    tpl = get_workflow_text(job)

    width, height = parse_resolution(job.get("resolution"))
    frames = frame_count(job.get("duration_seconds", 5), job.get("fps", 16))
    seed = job.get("seed")
    if not isinstance(seed, int) or seed <= 0:
        seed = uuid.uuid4().int % (2**63)

    subs = {
        "__PROMPT__": job.get("prompt", ""),
        "__NEGATIVE__": job.get("negative_prompt") or "",
        "__WIDTH__": width,
        "__HEIGHT__": height,
        "__FRAMES__": frames,
        "__FPS__": int(job.get("fps", 16)),
        "__SEED__": seed,
    }
    if mode == "i2v":
        src = job.get("source_image_url")
        if not src:
            raise RuntimeError("i2v job is missing source_image_url")
        subs["__IMAGE__"] = upload_image_to_comfy(src)

    for token, value in subs.items():
        tpl = tpl.replace(f'"{token}"', json.dumps(value))

    workflow = json.loads(tpl)
    workflow = apply_lora(workflow, job)
    return workflow, seed


def run_job(job):
    """Render one job through ComfyUI. Returns (mp4_bytes, thumb_bytes, ms, seed)."""
    workflow, seed = build_workflow(job)
    started = time.time()

    r = requests.post(
        f"{COMFY_URL}/prompt",
        json={"prompt": workflow, "client_id": uuid.uuid4().hex},
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(
            f"ComfyUI /prompt rejected the workflow: HTTP {r.status_code}: "
            f"{r.text[:300]}"
        )
    submit = r.json()
    if submit.get("node_errors"):
        raise RuntimeError(
            f"ComfyUI workflow validation failed: "
            f"{json.dumps(submit['node_errors'])[:300]}"
        )
    prompt_id = submit["prompt_id"]

    # Poll history until the prompt finishes.
    deadline = time.time() + COMFY_RENDER_TIMEOUT
    outputs = None
    while time.time() < deadline:
        entry = requests.get(
            f"{COMFY_URL}/history/{prompt_id}", timeout=30
        ).json().get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("completed") or status.get("status_str") == "success":
                outputs = entry.get("outputs", {})
                break
            if status.get("status_str") == "error":
                raise RuntimeError(
                    f"ComfyUI render error: {json.dumps(status)[:300]}"
                )
        time.sleep(5)
    if outputs is None:
        raise RuntimeError("ComfyUI render timed out")

    # Find the produced video file. VideoHelperSuite emits video outputs under
    # the legacy "gifs" key; tolerate "videos"/"images" too.
    video_ref = None
    for node_out in outputs.values():
        for key in ("gifs", "videos", "images"):
            for item in node_out.get(key, []):
                if str(item.get("filename", "")).lower().endswith((".mp4", ".webm")):
                    video_ref = item
                    break
            if video_ref:
                break
        if video_ref:
            break
    if not video_ref:
        raise RuntimeError("no video file found in the ComfyUI outputs")

    vr = requests.get(
        f"{COMFY_URL}/view",
        params={
            "filename": video_ref["filename"],
            "subfolder": video_ref.get("subfolder", ""),
            "type": video_ref.get("type", "output"),
        },
        timeout=300,
    )
    vr.raise_for_status()
    video_bytes = vr.content

    return video_bytes, make_thumbnail(video_bytes), int((time.time() - started) * 1000), seed


def make_thumbnail(video_bytes):
    """First-frame JPEG via ffmpeg. Best-effort — None on failure."""
    try:
        with tempfile.TemporaryDirectory() as td:
            vp = os.path.join(td, "v.mp4")
            tp = os.path.join(td, "t.jpg")
            with open(vp, "wb") as f:
                f.write(video_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-i", vp, "-frames:v", "1", "-q:v", "3", tp],
                check=True,
                capture_output=True,
                timeout=60,
            )
            with open(tp, "rb") as f:
                return f.read()
    except Exception as e:  # noqa: BLE001
        log("warn", "thumbnail extraction failed", error=str(e))
        return None
