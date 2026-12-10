"""Byte audit the raw Mini global projection boundary versus the full six-block pass."""

import argparse
import json
import os
import shutil
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena
from kvt_vllm.inkling_grid_reference_service import implementation_digest
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


@torch.inference_mode()
def run(a):
    os.environ["INKLING_DONOR_VISITS"] = "6"
    mini = Client(a.mini_port)
    _require(mini.metadata["implementation_sha256"] == implementation_digest(), "raw service differs")
    plan = json.loads(a.plan.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    result = dict(complete=False, implementation_sha256=implementation_digest(), records=[], quality_claim=False)
    try:
        for job in plan["items"]:
            ids = job["boundary"]["input_ids"][: job["prefix_length"]]
            expected = None
            for reference in (True, False):
                with ExitStack() as lifetime:
                    nonce = uuid.uuid4().hex
                    arena = DeviceArena.from_deployments(
                        a.directory / "mini" / nonce, mini.metadata, mini.metadata, ids
                    )
                    lifetime.callback(shutil.rmtree, arena.directory)
                    lifetime.callback(arena.close)
                    reply = mini.call(
                        "/grid-mini-reference" if reference else "/grid-mini-capture",
                        dict(nonce=nonce, artifact=nonce, input_ids=ids),
                    )
                    keys = [f"source/{r}/5/{s}" for s in ("cached_k", "cached_v") for r in range(8)] + ["embeddings"]
                    values = {k: arena.tensor(k).cpu().clone() for k in keys}
                    if reference:
                        expected = values
                    else:
                        equal = [k for k in keys if torch.equal(expected[k], values[k])]
                        row = dict(
                            uid=job["uid"],
                            prefix_tokens=len(ids),
                            prefix_sha256=digest(ids),
                            compared_tensors=len(keys),
                            equal_tensors=len(equal),
                            trace=reply["grid_feature_trace"],
                        )
                        result["records"].append(row)
                        atomic_write(a.output / "proof.json", result)
                        _require(len(equal) == len(keys), "raw Mini retained state differs")
            print(job["uid"], len(ids), "all17 exact", flush=True)
        result["complete"] = True
        atomic_write(a.output / "proof.json", result)
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "directory", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mini-port", type=int, default=19980)
    run(p.parse_args())
