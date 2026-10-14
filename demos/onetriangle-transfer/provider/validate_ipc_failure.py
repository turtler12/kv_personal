"""Actual GPU/API checks for nonfinite rejection and one-consumer replay denial."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.pop("PYTORCH_ALLOC_CONF", None)

import torch  # noqa: E402

from cache_exchange import ipc_released, publish_cache, remove_cache  # noqa: E402
from validate_decoder import post  # noqa: E402
from profiles import DEFAULT_PROFILE, get_profile  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    profile = get_profile(args.profile)
    owners = {}
    pairs = [
        (
            torch.zeros(
                1,
                profile.kv_heads,
                32,
                profile.head_dim,
                dtype=torch.bfloat16,
                device="cuda:0",
            ),
            torch.zeros(
                1,
                profile.kv_heads,
                32,
                profile.head_dim,
                dtype=torch.bfloat16,
                device="cuda:0",
            ),
        )
        for _ in range(profile.layers)
    ]
    results = {}
    for failure in ("nonfinite", "replay"):
        manifest = publish_cache(
            args.exchange,
            [42] * 32,
            pairs,
            ipc_owners=owners,
            identity=profile.identity,
            consumer_count=args.tp,
        )
        cache_id = manifest["cache_id"]
        if failure == "nonfinite":
            # Deliberately violate the producer's immutable-cache contract only
            # in this isolated synthetic test. Receiver must still reject it.
            allocation = owners[cache_id] if args.tp == 1 else owners[cache_id][-1]
            # Corrupt only the last rank to verify distributed error reporting.
            allocation[profile.layers - 1, 0, 0, 0] = float("nan")
            torch.cuda.synchronize()
        payload = {
            "model": profile.served_model,
            "prompt": [42] * 33,
            "max_tokens": 1,
            "temperature": 0,
            "kv_transfer_params": {"onetriangle_cache_id": cache_id},
        }
        first = post("http://127.0.0.1:8791", payload)
        if failure == "replay":
            assert first["status"] == 200
            rejected = post("http://127.0.0.1:8791", payload)
        else:
            rejected = first
        results[failure] = {
            "first": first,
            "rejected": rejected,
            "released": ipc_released(args.exchange, cache_id),
        }
        args.output.write_text(
            json.dumps({"passed": False, "checks": results}, indent=2)
        )
        assert rejected["status"] >= 400 and ipc_released(args.exchange, cache_id)
        with urlopen("http://127.0.0.1:8791/health", timeout=5) as response:
            assert response.status == 200
        native = post(
            "http://127.0.0.1:8791",
            {k: v for k, v in payload.items() if k != "kv_transfer_params"},
        )
        assert native["status"] == 200
        results[failure] = {
            "first": first,
            "rejected": rejected,
            "native_after": native,
            "released": True,
            "health": 200,
        }
        del owners[cache_id]
        remove_cache(args.exchange, cache_id)
    args.output.write_text(
        json.dumps({"passed": True, "checks": results}, indent=2) + "\n"
    )
    print("IPC failure isolation and replay checks passed", flush=True)


if __name__ == "__main__":
    main()
