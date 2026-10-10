"""Launch the pinned reference decoder with incompatible features disabled."""

import argparse
import json
import os
from pathlib import Path
import sys

from cache_exchange import TARGET_MODEL, TARGET_REVISION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--allow-cuda-ipc", action="store_true")
    args = parser.parse_args()
    # gpu_job.py uses expandable segments for the HF runtime. vLLM's external
    # KV validation requires stable allocations; change only this child process.
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    os.environ["PYTHONPATH"] = (
        str(Path(__file__).resolve().parent)
        + os.pathsep
        + os.environ.get("PYTHONPATH", "")
    )
    config = {
        "kv_connector": "OneTriangleConnector",
        "kv_connector_module_path": "onetriangle_connector",
        "kv_role": "kv_consumer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "shared_storage_path": str(args.exchange.resolve()),
            "allow_cuda_ipc": args.allow_cuda_ipc,
        },
    }
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            TARGET_MODEL,
            "--revision",
            TARGET_REVISION,
            "--served-model-name",
            "qwen3-32b",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(args.tp),
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.93",
            "--max-num-seqs",
            "1",
            "--max-num-batched-tokens",
            "16384",
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--no-async-scheduling",
            "--attention-backend",
            "FLASH_ATTN",
            "--block-size",
            "16",
            "--kv-transfer-config",
            json.dumps(config),
        ],
    )


if __name__ == "__main__":
    main()
