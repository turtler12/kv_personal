"""Small, same-host CUDA IPC compatibility probe between the pinned runtimes.

Synthetic data only. The producer stays alive until its single child releases
the imported tensor. The JSON carries fixed BF16 metadata, never pickled code.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.pop("PYTORCH_ALLOC_CONF", None)

import torch  # noqa: E402
from cuda_ipc import cancel_unpublished, copy_tensor, export_tensor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer-python")
    parser.add_argument("--receive", type=Path)
    parser.add_argument("--consumer-visible-devices")
    parser.add_argument("--consumer-container")
    parser.add_argument("--container-gpus", default="device=3")
    args = parser.parse_args()
    if args.receive:
        data = json.loads(args.receive.read_text())
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        copied = copy_tensor(data, (64, 8, 512, 256))
        torch.cuda.synchronize()
        assert bool((copied == 0.375).all())
        elapsed = (time.perf_counter() - start) * 1000
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "consumer_torch": torch.__version__,
                    "copy_ms": elapsed,
                    "bytes": copied.numel() * copied.element_size(),
                    "correct": True,
                }
            ),
            flush=True,
        )
        return
    tensor = torch.full((64, 8, 512, 256), 0.375, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    # Also test safe rollback of an allocation that was never published.
    cancelled = export_tensor(tensor)
    cancel_unpublished(cancelled)
    data = export_tensor(tensor)
    with tempfile.TemporaryDirectory(prefix="onetriangle-ipc-probe-") as temp:
        path = Path(temp) / "metadata.json"
        path.write_text(json.dumps(data))
        env = dict(os.environ)
        if args.consumer_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = args.consumer_visible_devices
        command = [args.consumer_python, __file__, "--receive", str(path)]
        if args.consumer_container:
            command = [
                "sudo",
                "-n",
                "docker",
                "run",
                "--rm",
                "--init",
                "--ipc",
                "host",
                "--gpus",
                args.container_gpus,
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{Path(__file__).resolve().parent}:/probe:ro",
                "-v",
                f"{temp}:/exchange:ro",
                "-e",
                "CUDA_VISIBLE_DEVICES=" + (args.consumer_visible_devices or "0"),
                "--entrypoint",
                "python3",
                args.consumer_container,
                "/probe/diagnose_cuda_ipc.py",
                "--receive",
                "/exchange/metadata.json",
            ]
        result = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        print(
            json.dumps(
                {
                    "producer_torch": torch.__version__,
                    "consumer_returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            ),
            flush=True,
        )
        result.check_returncode()
    del tensor
    gc.collect()


if __name__ == "__main__":
    main()
