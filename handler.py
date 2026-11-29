"""RunPod serverless worker for Lightricks LTX-2.5 (distilled, text/image -> video + audio)."""

import base64
import io
import logging
import os
import shutil
import tempfile
import time
import urllib.request

import runpod
import torch
from PIL import Image

from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.media_io import encode_media_segments
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.quantization_factory import QuantizationKind
from ltx_pipelines.utils.types import AutoDuration, ImageConditioningInput, OffloadMode

from model_store import ensure_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ltx25.handler")

MAX_INLINE_BYTES = 9 * 1024 * 1024  # RunPod /run caps payloads at 10 MB; leave room for JSON/base64 overhead
DEFAULTS = {
    "width": int(os.environ.get("DEFAULT_WIDTH", 1536)),
    "height": int(os.environ.get("DEFAULT_HEIGHT", 1024)),
    "num_frames": int(os.environ.get("DEFAULT_NUM_FRAMES", 121)),
    "frame_rate": float(os.environ.get("DEFAULT_FPS", 24.0)),
}
MAX_PIXELS_X_FRAMES = int(os.environ.get("MAX_PIXELS_X_FRAMES", 1920 * 1088 * 241))


# --------------------------------------------------------------------------- #
# Load once per worker (cold start)                                           #
# --------------------------------------------------------------------------- #
def load_pipeline() -> tuple[DistilledPipeline, bool]:
    t0 = time.time()
    files = ensure_models()
    log.info("Model files ready in %.0fs: %s", time.time() - t0, files)

    quant_name = os.environ.get("QUANTIZATION", "").strip().lower()
    quantization = QuantizationKind(quant_name).to_policy(files.transformer) if quant_name else None

    offload_name = os.environ.get("OFFLOAD", "none").strip().upper()
    offload_mode = OffloadMode[offload_name]

    model_paths = ModelPaths.from_split(
        transformer_path=files.transformer,
        text_encoder_path=files.text_encoder,
        video_vae_path=files.video_vae,
        audio_vae_path=files.audio_vae,
        duration_head_path=files.duration_head,
    )
    pipe = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=files.spatial_upsampler,
        loras=[],
        quantization=quantization,
        offload_mode=offload_mode,
    )
    log.info(
        "Pipeline ready in %.0fs (quantization=%s, offload=%s)",
        time.time() - t0, quant_name or "none", offload_name,
    )
    return pipe, files.duration_head is not None


PIPE, HAS_DURATION_HEAD = load_pipeline()


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _load_image_bytes(spec: dict) -> bytes:
    if spec.get("url"):
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "ltx25-runpod-worker"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    if spec.get("base64"):
        data = spec["base64"]
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        return base64.b64decode(data)
    if spec.get("path"):  # e.g. a file already on the network volume
        with open(spec["path"], "rb") as f:
            return f.read()
    raise ValueError("each image needs one of: url, base64, path")


def _collect_images(inp: dict, workdir: str) -> list[ImageConditioningInput]:
    specs = list(inp.get("images") or [])
    # Shorthand for plain image-to-video: image_url / image_base64 -> first frame
    if inp.get("image_url") or inp.get("image_base64"):
        specs.insert(0, {
            "url": inp.get("image_url"),
            "base64": inp.get("image_base64"),
            "frame": 0,
            "strength": inp.get("image_strength", 1.0),
        })
    out = []
    for i, spec in enumerate(specs):
        img = Image.open(io.BytesIO(_load_image_bytes(spec))).convert("RGB")
        path = os.path.join(workdir, f"cond_{i}.png")
        img.save(path)
        out.append(ImageConditioningInput.at(path, int(spec.get("frame", 0)), float(spec.get("strength", 1.0))))
    return out


def _resolve_num_frames(inp: dict, fps: float):
    if inp.get("duration_seconds") is not None:
        n = round(float(inp["duration_seconds"]) * fps)
        return max(9, (n // 8) * 8 + 1)
    if "num_frames" in inp and inp["num_frames"] is None:  # explicit null -> let the model pick
        if not HAS_DURATION_HEAD:
            raise ValueError("auto duration needs ENABLE_AUTO_DURATION=1 on the worker")
        return AutoDuration()
    n = int(inp.get("num_frames", DEFAULTS["num_frames"]))
    if n % 8 != 1:
        raise ValueError(f"num_frames must be 8k+1 (e.g. 97, 121, 161, 241); got {n}")
    return n


def _deliver(video_path: str, job_id: str) -> dict:
    size = os.path.getsize(video_path)
    if os.environ.get("BUCKET_ENDPOINT_URL"):
        from runpod.serverless.utils import rp_upload

        url = rp_upload.upload_file_to_bucket(
            file_name=f"{job_id}.mp4",
            file_location=video_path,
            bucket_name=os.environ.get("BUCKET_NAME") or None,
            prefix=os.environ.get("BUCKET_PREFIX") or None,
            extra_args={"ContentType": "video/mp4"},
        )
        return {"video_url": url, "bytes": size}
    if size <= MAX_INLINE_BYTES:
        with open(video_path, "rb") as f:
            return {"video_base64": base64.b64encode(f.read()).decode(), "bytes": size}
    if os.path.isdir("/runpod-volume"):
        dest_dir = "/runpod-volume/outputs"
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{job_id}.mp4")
        shutil.copyfile(video_path, dest)
        return {"video_path": dest, "bytes": size, "note": "too large to return inline; saved on network volume"}
    raise RuntimeError(
        f"video is {size / 1e6:.1f} MB, over RunPod's inline limit. Set BUCKET_* env vars for S3 upload "
        "or attach a network volume."
    )


# --------------------------------------------------------------------------- #
# Handler                                                                      #
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    prompt = (inp.get("prompt") or "").strip()
    if not prompt:
        return {"error": "input.prompt is required"}

    try:
        width = int(inp.get("width", DEFAULTS["width"]))
        height = int(inp.get("height", DEFAULTS["height"]))
        if width % 64 or height % 64:
            raise ValueError(f"width and height must be multiples of 64; got {width}x{height}")
        fps = float(inp.get("frame_rate", DEFAULTS["frame_rate"]))
        num_frames = _resolve_num_frames(inp, fps)
        if isinstance(num_frames, int) and width * height * num_frames > MAX_PIXELS_X_FRAMES:
            raise ValueError("requested resolution x frames exceeds MAX_PIXELS_X_FRAMES for this worker")
        seed = int(inp["seed"]) if inp.get("seed") is not None else int.from_bytes(os.urandom(4), "little")

        with tempfile.TemporaryDirectory() as workdir:
            images = _collect_images(inp, workdir)
            t0 = time.time()
            chunks, frames_out, _ = PIPE.stream_chunks(
                prompt=prompt,
                seed=seed,
                height=height,
                width=width,
                frame_rate=fps,
                images=images,
                num_frames=num_frames,
                enhance_prompt=bool(inp.get("enhance_prompt", False)),
            )
            out_path = os.path.join(workdir, "output.mp4")
            encode_media_segments(chunks, fps=fps, output_path=out_path, video_chunks_number=None)
            gen_s = time.time() - t0
            result = _deliver(out_path, job.get("id", "local"))
    except (ValueError, KeyError) as e:
        return {"error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result.update({
        "seed": seed,
        "width": width,
        "height": height,
        "num_frames": frames_out,
        "frame_rate": fps,
        "duration_seconds": round(frames_out / fps, 2),
        "generation_seconds": round(gen_s, 1),
    })
    return result


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
