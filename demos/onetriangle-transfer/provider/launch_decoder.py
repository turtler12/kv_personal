"""Launch the pinned reference decoder with incompatible features disabled."""

import argparse
import json
import os
from pathlib import Path
import sys

from profiles import DEFAULT_PROFILE, PROFILES, get_profile, validate_snapshot_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--allow-cuda-ipc", action="store_true")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default=os.environ.get("ONETRIANGLE_MODEL_PROFILE", DEFAULT_PROFILE),
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.93)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    model = profile.target_model
    if args.model_path:
        model = str(
            validate_snapshot_path(
                args.model_path, profile.target_model, profile.target_revision
            )
        )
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
            "profile": profile.name,
        },
    }
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            model,
            "--revision",
            profile.target_revision,
            "--served-model-name",
            profile.served_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(args.tp),
            "--max-model-len",
            str(profile.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--max-num-seqs",
            "1",
            "--max-num-batched-tokens",
            str(profile.max_model_len),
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
