FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir \
      torch==2.7.0 transformers==4.48.2 accelerate==1.2.1 \
      bitsandbytes==0.45.2 safetensors==0.5.2

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/onetriangle
COPY research/router/ research/router/
COPY demos/onetriangle-transfer/sparse_context/ demos/onetriangle-transfer/sparse_context/
RUN mkdir -p demos/onetriangle_transfer \
    && cp -a demos/onetriangle-transfer/sparse_context demos/onetriangle_transfer/sparse_context \
    && touch demos/__init__.py demos/onetriangle_transfer/__init__.py

ENV HF_HOME=/model-cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=8 \
    PYTHONPATH=/opt/onetriangle:/opt/onetriangle/research
EXPOSE 8782
ENTRYPOINT ["python3", "-m", "demos.onetriangle_transfer.sparse_context.service"]
