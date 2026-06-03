# Video runner workflows

The agent renders each job with a ComfyUI **API-format** workflow. It first
asks the Worker for the active dashboard-managed workflow for the mode; if none
is set it falls back to a file baked into the image — `t2v.json` / `i2v.json`
in this directory. Either way it substitutes per-job values and POSTs the graph
to the local ComfyUI server.

The baked `t2v.json` / `i2v.json` are **not committed** — build them in
ComfyUI, export here, and they ship in the image as the fallback. Day to day
you author + upload workflows from the dashboard instead (authored in the GCE
ComfyUI editor — see `gce-comfyui-setup.md`).

## Placeholder tokens

Before exporting, put these tokens — **quoted** — into the matching fields of
your workflow. The agent replaces each quoted token with a JSON literal, so a
string token becomes a quoted string and a numeric token becomes a bare number.

| Token            | Goes in                                     | Type   |
|------------------|---------------------------------------------|--------|
| `"__PROMPT__"`   | positive prompt text                        | string |
| `"__NEGATIVE__"` | negative prompt text                        | string |
| `"__WIDTH__"`    | latent / empty-video width                  | number |
| `"__HEIGHT__"`   | latent / empty-video height                 | number |
| `"__FRAMES__"`   | frame count (clip length)                   | number |
| `"__FPS__"`      | frame rate on the Video Combine node        | number |
| `"__SEED__"`     | sampler seed                                | number |
| `"__IMAGE__"`    | **i2v only** — the Load Image node's `image`| string |

Example — a CLIP Text Encode node's inputs in the exported JSON:

    "inputs": { "text": "__PROMPT__", "clip": ["38", 0] }

The agent rewrites that to `"text": "a cat, masterpiece, ..."` at submit time.
Resolution labels map to dimensions in `agent.py` (`RESOLUTIONS`): 720p →
1280×720, 480p → 832×480. Frame count is derived from duration × fps and
rounded to Wan2.2's required `4n+1`.

## Recommended node setup (Wan2.2 + Lightning)

Build a standard Wan2.2 video graph in ComfyUI, add the Lightning LoRA, then
wire in the tokens:

- **Load** the Wan2.2 diffusion model(s), VAE, and umt5 text encoder.
- **Lightning LoRA** (lightx2v / Wan2.2-Lightning) on the model — the big cost
  lever: ~4-8 sampler steps instead of 20-40.
- **KSampler** — steps at the Lightning-recommended count; seed = `"__SEED__"`.
- **CLIP Text Encode** ×2 — `"__PROMPT__"` (positive) and `"__NEGATIVE__"`.
- **Empty latent video / size node** — `"__WIDTH__"`, `"__HEIGHT__"`,
  `"__FRAMES__"`.
- **i2v only** — a **Load Image** node whose `image` field is `"__IMAGE__"`;
  the agent uploads the source frame to ComfyUI and passes back its filename.
- **Video Combine** (VideoHelperSuite) — `format` = `video/h264-mp4`,
  `frame_rate` = `"__FPS__"`. Its `.mp4` output is what the agent ships back.

## Optional uploaded-LoRA slot(s)

Three placeholder conventions are honoured — pick whichever matches your
workflow, or mix multi-slot with the legacy single slot for back-compat.

### Multi-LoRA (Wan2.2 dual-expert) — recommended

Wan2.2 loads HIGH-noise and LOW-noise expert checkpoints into separate
sampling passes. Author **one** `LoraLoaderModelOnly` anchor on each pass,
between that pass's expert load and its KSampler, with these `lora_name`
values:

| Placeholder       | Goes on               |
|-------------------|-----------------------|
| `__LORA_HIGH__`   | HIGH-noise expert chain |
| `__LORA_LOW__`    | LOW-noise expert chain  |

At submit time, the runner reads `params_json.loras` — an array of
`{id, filename, strength, noise_pass}` where `noise_pass` is `"high"`,
`"low"`, or `"both"`:

* `"high"` LoRAs land on `__LORA_HIGH__`'s chain only.
* `"low"` LoRAs land on `__LORA_LOW__`'s chain only.
* `"both"` LoRAs land on both chains at the same strength.

For each anchor, the runner **clones it once per LoRA assigned to that pass**,
chains the clones in series (`MODEL` out of clone N → `MODEL` in of clone N+1),
and rewires downstream consumers to the last clone. An anchor that ends up
with zero LoRAs is bypassed end-to-end.

The Lightning LoRA stays a separate always-on node — it's a per-mode constant
(staged from `models.txt`), not a user selection.

### Legacy single-LoRA slot

Workflows authored before the multi-LoRA convention used **one**
`LoraLoader` / `LoraLoaderModelOnly` node with `lora_name = "__LORA__"` —
filled from `params_json.lora` (singleton shape) or bypassed when no LoRA was
selected. This still works for older workflows + single-LoRA admin jobs.

If a workflow has **both** the legacy slot AND multi-slot anchors, the runner
treats it as a multi-slot workflow and bypasses the legacy `__LORA__` to
avoid double-applying.

## Exporting

In ComfyUI: Settings → enable **Dev mode Options**, then use **Save (API
Format)**. For the image-baked fallback, save the files here as `t2v.json` /
`i2v.json` and rebuild the Docker image. Day to day, paste the exported JSON
into the dashboard's Workflows section and activate it — no rebuild needed.
