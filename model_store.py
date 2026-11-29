"""Download (once) and locate the LTX-2.5 weight files the worker needs.

Weights live on the RunPod volume mounted at /runpod-volume (network or global volume),
so they survive across workers and only download the first time.

Global volumes don't support file locking or atomic rename, so this streams each file
straight to its final path and writes a small "<file>.done" marker once it is complete,
instead of using huggingface_hub's lock-and-rename download.
"""

import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger("ltx25.models")

REPO_ID = os.environ.get("LTX_REPO_ID", "Lightricks/LTX-2.5")
REVISION = os.environ.get("LTX_REVISION", "main")
CHUNK = 16 * 1024 * 1024


def default_model_dir() -> str:
    if os.environ.get("MODEL_DIR"):
        return os.environ["MODEL_DIR"]
    if os.path.isdir("/runpod-volume"):
        return "/runpod-volume/models/ltx-2.5"
    return "/models/ltx-2.5"


@dataclass(frozen=True)
class LTXFiles:
    transformer: str
    text_encoder: str
    video_vae: str
    audio_vae: str
    spatial_upsampler: str
    duration_head: str | None


def _files_for_config() -> dict[str, str | None]:
    quant = os.environ.get("QUANTIZATION", "").strip().lower()
    vae = os.environ.get("VIDEO_VAE", "diff").strip().lower()  # "diff" (quality) | "conv" (faster/lighter)

    transformer = (
        "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
        if quant == "nvfp4-prequant"
        else "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    )
    video_vae = (
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
        if vae == "conv"
        else "vae/ltx-2.5-video-vae-bf16.safetensors"
    )
    use_duration_head = os.environ.get("ENABLE_AUTO_DURATION", "1") == "1"
    return {
        "transformer": transformer,
        "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae": video_vae,
        "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "spatial_upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "duration_head": "model_patches/ltx-2.5-duration-head-bf16.safetensors" if use_duration_head else None,
    }


def _stream_download(rel: str, dest: str, token: str | None, attempts: int = 5) -> None:
    url = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{rel}"
    headers = {"User-Agent": "ltx25-runpod-worker"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    for attempt in range(1, attempts + 1):
        try:
            done = os.path.getsize(dest) if os.path.exists(dest) else 0
            req_headers = dict(headers)
            if done:
                req_headers["Range"] = f"bytes={done}-"
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                if done and r.status != 206:  # server ignored the range: start over
                    done = 0
                total = done + int(r.headers.get("Content-Length") or 0)
                with open(dest, "ab" if done else "wb") as f:
                    last = time.time()
                    while chunk := r.read(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 30:
                            log.info("  %s: %.1f / %.1f GB", rel, done / 1e9, total / 1e9)
                            last = time.time()
            if total and os.path.getsize(dest) != total:
                raise IOError(f"size mismatch for {rel}: {os.path.getsize(dest)} != {total}")
            return
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise RuntimeError(
                    f"HTTP {e.code} for {rel}: accept the terms at https://huggingface.co/{REPO_ID} "
                    "and set HF_TOKEN to a Read token"
                ) from e
            if attempt == attempts:
                raise
            log.warning("download of %s failed (%s), retry %d/%d", rel, e, attempt, attempts - 1)
            time.sleep(5 * attempt)
        except Exception as e:  # noqa: BLE001
            if attempt == attempts:
                raise
            log.warning("download of %s failed (%s), retry %d/%d", rel, e, attempt, attempts - 1)
            time.sleep(5 * attempt)


def ensure_models(model_dir: str | None = None) -> LTXFiles:
    """Return local paths for every needed file, downloading any that are missing."""
    model_dir = model_dir or default_model_dir()
    os.makedirs(model_dir, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    resolved: dict[str, str | None] = {}
    for key, rel in _files_for_config().items():
        if rel is None:
            resolved[key] = None
            continue
        local = os.path.join(model_dir, rel)
        marker = local + ".done"
        if not (os.path.isfile(local) and os.path.isfile(marker)):
            log.info("Downloading %s from %s (first run only)...", rel, REPO_ID)
            _stream_download(rel, local, token)
            with open(marker, "w") as f:
                f.write(str(os.path.getsize(local)))
        resolved[key] = local
    return LTXFiles(**resolved)


if __name__ == "__main__":
    # Pre-download onto a volume from a pod:  MODEL_DIR=/workspace-global/models/ltx-2.5 python model_store.py
    logging.basicConfig(level=logging.INFO)
    print(ensure_models())
"""Download (once) and locate the LTX-2.5 weight files the worker needs.

Weights live on a RunPod network volume when one is attached (/runpod-volume),
so they survive across workers and only download the first time.
"""

import logging
import os
from dataclasses import dataclass

from huggingface_hub import hf_hub_download

log = logging.getLogger("ltx25.models")

REPO_ID = os.environ.get("LTX_REPO_ID", "Lightricks/LTX-2.5")


def default_model_dir() -> str:
    if os.environ.get("MODEL_DIR"):
        return os.environ["MODEL_DIR"]
    if os.path.isdir("/runpod-volume"):
        return "/runpod-volume/models/ltx-2.5"
    return "/models/ltx-2.5"


@dataclass(frozen=True)
class LTXFiles:
    transformer: str
    text_encoder: str
    video_vae: str
    audio_vae: str
    spatial_upsampler: str
    duration_head: str | None


def _files_for_config() -> dict[str, str | None]:
    quant = os.environ.get("QUANTIZATION", "").strip().lower()
    vae = os.environ.get("VIDEO_VAE", "diff").strip().lower()  # "diff" (quality) | "conv" (faster/lighter)

    transformer = (
        "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
        if quant == "nvfp4-prequant"
        else "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    )
    video_vae = (
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
        if vae == "conv"
        else "vae/ltx-2.5-video-vae-bf16.safetensors"
    )
    use_duration_head = os.environ.get("ENABLE_AUTO_DURATION", "1") == "1"
    return {
        "transformer": transformer,
        "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae": video_vae,
        "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "spatial_upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "duration_head": "model_patches/ltx-2.5-duration-head-bf16.safetensors" if use_duration_head else None,
    }


def ensure_models(model_dir: str | None = None) -> LTXFiles:
    """Return local paths for every needed file, downloading any that are missing."""
    model_dir = model_dir or default_model_dir()
    os.makedirs(model_dir, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    resolved: dict[str, str | None] = {}
    for key, rel in _files_for_config().items():
        if rel is None:
            resolved[key] = None
            continue
        local = os.path.join(model_dir, rel)
        if os.path.isfile(local) and os.path.getsize(local) > 0:
            resolved[key] = local
            continue
        log.info("Downloading %s from %s (first run only)...", rel, REPO_ID)
        resolved[key] = hf_hub_download(repo_id=REPO_ID, filename=rel, local_dir=model_dir, token=token)
    return LTXFiles(**resolved)


if __name__ == "__main__":
    # Pre-download onto a network volume from a cheap pod:  python model_store.py
    logging.basicConfig(level=logging.INFO)
    print(ensure_models())
