# LTX-2.5 on RunPod Serverless

A queue-based RunPod worker for `Lightricks/LTX-2.5` using the official `ltx-pipelines`
**DistilledPipeline** (8+4 steps, two-stage with 2x spatial upscaler, video **and** audio in one MP4).
Text-to-video, image-to-video, and multi-keyframe conditioning.

```
Dockerfile        ubuntu 24.04 + uv + Lightricks/LTX-2 (pinned commit) + runpod
handler.py        loads the pipeline once per worker, handles jobs
model_store.py    downloads only the needed weights (~66 GB) to the network volume, once
client.py         submit a job and save the MP4
test_input.json   picked up automatically by `python handler.py` for a local test
```

## 1. Before you start

1. **Accept the model terms** at https://huggingface.co/Lightricks/LTX-2.5 and create a **Read** token.
   (Without this, downloads fail with 401/403.)
2. **License**: free for commercial use under the LTX-2.x Community License if your entity is under
   $10M annual revenue; above that you need a paid agreement with Lightricks.

## 2. Build and push the image

```bash
docker build --platform linux/amd64 -t YOUR_DOCKERHUB/ltx25-runpod:0.1 .
docker push YOUR_DOCKERHUB/ltx25-runpod:0.1
```

The image holds only code and PyTorch/CUDA wheels, with no weights inside. You can also push this folder to GitHub and use
**Serverless → New Endpoint → Import Git Repository**, so RunPod builds the image for you.

## 3. Create a network volume (strongly recommended)

**Storage → Network Volume**: **100 GB** or more, in a datacenter that has the GPU you want.
The first worker downloads the weights to `/runpod-volume/models/ltx-2.5`; every later worker reuses them.

To avoid a slow first cold start, pre-fill the volume from a cheap pod with the volume attached:

```bash
pip install huggingface_hub && export HF_TOKEN=hf_xxx
python model_store.py          # MODEL_DIR defaults to /runpod-volume/models/ltx-2.5 (point it at /workspace/... on a pod)
```

> Why not RunPod's "cached models" feature? It downloads the **entire** HF repo. This repo holds both
> 22B transformers plus int8/NVFP4 variants, far more than the ~66 GB this worker needs.

## 4. Create the endpoint

**Serverless → New Endpoint → Docker image** → `YOUR_DOCKERHUB/ltx25-runpod:0.1`

| Setting | Value |
|---|---|
| GPU | **80 GB (H100 / A100 80GB)** to start. See the VRAM table below for smaller cards |
| Network volume | the volume from step 3 |
| Container disk | 30 GB |
| Execution timeout | 1800 s (the first run may download weights) |
| Idle timeout | 60–300 s, since loading ~66 GB of weights takes a while |
| FlashBoot | on |
| Allowed CUDA versions | **13.x only**. The pinned LTX-2 uses torch 2.13 + cu132 and needs a recent driver |

**Environment variables**

| Var | Default | Notes |
|---|---|---|
| `HF_TOKEN` | – | **required** (gated repo) |
| `QUANTIZATION` | *(none)* | `fp8-cast` for 48 GB cards; `nvfp4-prequant` on Blackwell (downloads the NVFP4 transformer) |
| `OFFLOAD` | `none` | `cpu` streams weights from RAM (~36 GB RAM, about 5 GB VRAM), slower |
| `VIDEO_VAE` | `diff` | `conv` is the faster, lighter decoder with slightly lower quality |
| `ENABLE_AUTO_DURATION` | `1` | loads the duration head, so `num_frames: null` lets the model pick length |
| `DEFAULT_WIDTH/HEIGHT/NUM_FRAMES/FPS` | 1536/1024/121/24 | |
| `BUCKET_ENDPOINT_URL`, `BUCKET_ACCESS_KEY_ID`, `BUCKET_SECRET_ACCESS_KEY`, `BUCKET_NAME` | – | S3/R2 upload; returns a presigned `video_url` (recommended) |

**Suggested starting points (validate on your own runs):**

| GPU | Settings |
|---|---|
| H100 / A100 80GB, H200, B200 | defaults |
| L40S / A6000 / RTX 6000 Ada (48 GB) | `QUANTIZATION=fp8-cast` |
| RTX 4090 / 5090 (24–32 GB) | `QUANTIZATION=fp8-cast`, `OFFLOAD=cpu`, `VIDEO_VAE=conv`, lower resolution |

## 5. Call it

```bash
curl -X POST https://api.runpod.ai/v2/$ENDPOINT_ID/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d @test_input.json
# then GET https://api.runpod.ai/v2/$ENDPOINT_ID/status/<job id>
```

Or: `python client.py "a red fox trotting through fresh snow at dawn" --image fox.jpg`

**Input**

| Field | Default | Notes |
|---|---|---|
| `prompt` | **required** | detailed prompts help; describe sound too, since audio is generated |
| `width`, `height` | 1536×1024 | **multiples of 64** (two-stage pipeline) |
| `num_frames` | 121 | must be **8k+1** (97, 121, 161, 241…). `null` lets the model pick (auto duration) |
| `duration_seconds` | – | alternative to `num_frames`, snapped to 8k+1 |
| `frame_rate` | 24 | |
| `seed` | random | returned in output |
| `image_url` / `image_base64`, `image_strength` | – | image-to-video from the first frame |
| `images` | – | keyframes: `[{"url"\|"base64"\|"path": ..., "frame": 0, "strength": 1.0}, ...]` |
| `enhance_prompt` | false | Gemma rewrites the prompt first |

**Output**: `video_url` (if S3 is configured), else `video_base64` if the file is under 9 MB, else
`video_path` on the network volume. Also returns `seed`, `num_frames`, `duration_seconds`, `generation_seconds`.
RunPod caps job payloads at 10 MB (`/run`) and 20 MB (`/runsync`), so set up S3/R2 for anything long or high-res.
Use `/run` + polling: generations usually take longer than `/runsync` waits.

## Local test (on a GPU box)

```bash
docker run --gpus all -e HF_TOKEN=hf_xxx -e MODEL_DIR=/models -v $PWD/models:/models \
  YOUR_DOCKERHUB/ltx25-runpod:0.1      # runs test_input.json once, then exits
```

## Troubleshooting

- **401/403 on download**: accept the terms on the model page; check that `HF_TOKEN` is a Read token.
- **Worker crashes at start with a CUDA/driver error**: restrict the endpoint to CUDA 13.x hosts.
- **CUDA OOM**: add `QUANTIZATION=fp8-cast`, then `OFFLOAD=cpu`, or lower resolution or frames.
- **`num_frames must be 8k+1`** / **multiples of 64**: these are model constraints.
- **Upgrading LTX-2**: change `LTX2_COMMIT` in the Dockerfile. The handler calls `DistilledPipeline.stream_chunks`
  and `encode_media_segments`, so check those signatures if a newer commit breaks.
