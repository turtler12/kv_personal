#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/onetriangle-inference-endpoint-20261007
python3 demos/onetriangle-transfer/benchmark_endpoint.py \
 --base-url http://127.0.0.1:8780 \
 --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
 --output runs/endpoint-http-v3.json --documents 128 --request-format context
