"""Audit capture-only storage, streamed GPU projection, and sharded residuals.

This is an outside-timing infrastructure gate, not an answer-quality benchmark.
The CPU reference, GPU residual with exact CPU features, and GPU projection are
reported separately. Numerical differences never silently inherit CPU quality.
"""

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_capture_only_arena import create
from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena
from kvt_vllm.inkling_grid_feature_pool import feature_pool, save_pool
from kvt_vllm.inkling_grid_reference import compact_ids, copy_and_correct, load_weights, project_columns
from kvt_vllm.inkling_grid_reference_service import implementation_digest
from kvt_vllm.inkling_grid_sharded import ShardedResidual, project_source
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def comparison(actual, expected):
    actual, expected = actual.cpu(), expected.cpu()
    delta = actual.float() - expected.float()
    return dict(exact=torch.equal(actual, expected), elements=actual.numel(),
                max_abs=delta.abs().max().item(), rms=delta.square().mean().sqrt().item())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    os.environ["INKLING_DONOR_VISITS"] = "6"
    mini, small = Client(args.mini_port), Client(args.small_port)
    _require(all(c.metadata["implementation_sha256"] == implementation_digest() for c in (mini, small)),
             "reference service implementation differs")
    _require(all(not c.metadata["settings"]["enable_prefix_caching"] for c in (mini, small)),
             "prefix caching must be disabled")
    plan = json.loads(args.plan.read_text())
    check_plan(plan)
    _require(1 <= len(plan["items"]) <= 2, "gate must use one or two bounded proof prompts")
    args.output.mkdir(parents=True, exist_ok=False)
    weights, _ = load_weights(args.weights)
    rows = []
    try:
        for job in plan["items"]:
            nonce = uuid.uuid4().hex
            ids, prefix = job["boundary"]["input_ids"], job["prefix_length"]
            head = job["boundary"]["native_head_tokens"]
            short, anchors = compact_ids(ids, prefix, head)
            source_name, target_name = digest([nonce, "source"]), digest([nonce, "target"])
            source = create(args.directory / "mini" / source_name, mini.metadata, ids[:prefix])
            target = candidate = None
            try:
                target = DeviceArena.from_deployments(args.directory / "small" / target_name,
                                                     small.metadata, small.metadata, short[:len(anchors)])
                donor = mini.call("/grid-mini-capture", dict(nonce=nonce, input_ids=ids[:prefix], artifact=source_name))
                capture = small.call("/grid-native-capture",
                                     dict(nonce=nonce, input_ids=short[:len(anchors)], artifact=target_name))
                columns = [source.tensor(f"source/{r}/5/{s}").flatten(1).cpu()
                           for s in ("cached_k", "cached_v") for r in range(8)]
                columns.append(source.tensor("embeddings").flatten(1).cpu())
                expected_projection = project_columns(columns, weights["projection"])
                gpu_projection = project_source(source, weights["projection"])
                phi = feature_pool(expected_projection, anchors, head)
                pool_receipt = save_pool(args.output / f"{nonce}.features.pt", expected_projection, anchors, head,
                                         nonce=nonce, prefix_sha256=digest(ids[:prefix]),
                                         weights_index_sha256=file_digest(args.weights / "index.json"))
                copy_and_correct(target, expected_projection, anchors, head, weights)
                expected = {name: target.tensor(name).cpu().clone() for name in target.slots
                            if name.startswith("target/")}
                candidate = DeviceArena.from_deployments(args.directory / "small" / digest([nonce, "gpu"]),
                                                        small.metadata, small.metadata, short[:len(anchors)])
                for rank in range(8):
                    candidate.claim("source", rank)
                    buffer = candidate.local_buffer(f"source/{rank}")
                    buffer.copy_(target.local_buffer(f"source/{rank}"))
                    torch.cuda.synchronize(buffer.device)
                    candidate.publish("source", rank, nonce)
                devices = [candidate.local_buffer(f"target/{rank}").device for rank in range(8)]
                mapped = ShardedResidual(weights, devices).apply(candidate, phi, head)
                states = {name: comparison(candidate.tensor(name), value) for name, value in expected.items()}
                _require(len(states) == 2304, "incomplete receiver audit")
                row = dict(uid=job["uid"], nonce=nonce, original_input_sha256=digest(ids),
                           donor=donor, capture=capture, capture_only=source.config["capture_only"],
                           unused_target_slots=sum(n.startswith("target/") for n in source.slots),
                           projection=comparison(gpu_projection, expected_projection), feature_pool=pool_receipt,
                           residual=mapped, target_states=states,
                           exact_target_states=sum(v["exact"] for v in states.values()),
                           timing_claim=False, quality_claim=False)
                rows.append(row)
                atomic_write(args.output / "summary.json", dict(complete=False, rows=rows))
            finally:
                source.close()
                shutil.rmtree(source.directory)
                if target is not None:
                    target.close()
                    shutil.rmtree(target.directory)
                if candidate is not None:
                    candidate.close()
                    shutil.rmtree(candidate.directory)
        atomic_write(args.output / "summary.json", dict(complete=True, rows=rows,
                     weights_index_sha256=file_digest(args.weights / "index.json"),
                     client_sha256=file_digest(__file__), deployment=dict(mini=mini.metadata, small=small.metadata)))
    finally:
        POOL.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "directory", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mini-port", type=int, default=19980)
    parser.add_argument("--small-port", type=int, default=19981)
    run(parser.parse_args())
