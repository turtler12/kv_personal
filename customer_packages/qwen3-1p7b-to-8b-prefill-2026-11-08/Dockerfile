FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface \
    KVT_MAP_FUSED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gosu python3 python3-pip python3-venv tini \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages \
      --index-url https://download.pytorch.org/whl/cu128 \
      'torch==2.9.1+cu128' \
    && python3 -m pip install --break-system-packages \
      'accelerate==1.12.0' \
      'huggingface-hub==0.36.0' \
      'numpy==2.3.5' \
      'safetensors==0.7.0' \
      'transformers==4.57.3'

WORKDIR /app
COPY kvt /app/kvt
COPY scripts/runtime-entrypoint.sh /usr/local/bin/runtime-entrypoint
RUN chmod 0755 /usr/local/bin/runtime-entrypoint \
    && mkdir -p /models /cache/huggingface /cache/mapper \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin kvt \
    && chown -R kvt:kvt /app /cache

EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/runtime-entrypoint"]
