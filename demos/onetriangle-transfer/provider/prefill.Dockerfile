FROM python:3.10-slim-bookworm

RUN pip install --no-cache-dir torch==2.7.0 transformers==4.57.3 accelerate==1.14.0 safetensors==0.6.2 numpy==2.2.6
WORKDIR /opt/onetriangle
COPY demos/onetriangle-transfer/*.py demos/onetriangle-transfer/
COPY demos/onetriangle-transfer/provider/*.py demos/onetriangle-transfer/provider/
COPY research/router/ research/router/
ENV HF_HOME=/model-cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=8 \
    PYTHONPATH=/opt/onetriangle:/opt/onetriangle/research
EXPOSE 8781
ENTRYPOINT ["python", "demos/onetriangle-transfer/provider/service.py"]
