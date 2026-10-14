FROM vllm/vllm-openai:v0.31.0
WORKDIR /opt/onetriangle/provider
COPY demos/onetriangle-transfer/provider/cache_exchange.py ./
COPY demos/onetriangle-transfer/provider/profiles.py ./
COPY demos/onetriangle-transfer/provider/cuda_ipc.py ./
COPY demos/onetriangle-transfer/provider/onetriangle_connector.py ./
COPY demos/onetriangle-transfer/provider/launch_decoder.py ./
ENV HF_HOME=/model-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["python3", "/opt/onetriangle/provider/launch_decoder.py"]
