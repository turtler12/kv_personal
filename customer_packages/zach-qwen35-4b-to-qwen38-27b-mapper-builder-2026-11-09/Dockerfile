ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/kv_cache
COPY . /opt/kv_cache

RUN python -m pip install --upgrade pip \
    && python -m pip install /opt/kv_cache/customer_packages/zach-qwen35-4b-to-qwen38-27b-mapper-builder-2026-11-09

RUN useradd --create-home --uid 10001 mapper \
    && mkdir -p /outputs /cache/huggingface \
    && chown -R mapper:mapper /outputs /cache/huggingface

USER mapper
ENTRYPOINT ["qwen-mapper-builder"]
CMD ["--help"]
