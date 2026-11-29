# RunPod serverless worker for Lightricks LTX-2.5
# Weights are NOT baked in (~66 GB). They download once to the network volume on first start.
FROM ubuntu:24.04

ARG LTX2_REPO=https://github.com/Lightricks/LTX-2.git
# Pinned commit of Lightricks/LTX-2 this worker was written against (2026-11-24). Bump deliberately.
ARG LTX2_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON=3.12 \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    HF_HOME=/runpod-volume/hf-home \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# git for the clone; gcc for Triton's runtime kernel compilation; ffmpeg libs for PyAV fallbacks
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /opt
RUN git clone ${LTX2_REPO} LTX-2 && cd LTX-2 && git checkout ${LTX2_COMMIT}

WORKDIR /opt/LTX-2
# Official install (README): uv sync --extra natten  (natten = fastest video VAE decode on Linux/CUDA)
RUN uv sync --extra natten \
    && uv pip install --python .venv/bin/python "runpod>=1.7" "huggingface_hub>=0.34" boto3 pillow

ENV PATH="/opt/LTX-2/.venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/LTX-2/.venv

WORKDIR /app
COPY model_store.py handler.py test_input.json ./

CMD ["python", "-u", "handler.py"]
