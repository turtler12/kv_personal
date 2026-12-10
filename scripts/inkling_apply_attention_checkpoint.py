"""Apply a frozen per-head correction to already published BF16 native-shaped Small prefixes."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_attention_adapter import apply_head_correction
from kvt_vllm.inkling_pilot import bind_root
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, save_rank, verify_ranks
from scripts.inkling_ridge_fit import file_digest


@torch.inference_mode()
def transform(args):
    def read(p):
        return json.loads(p.read_text())

    plan = read(args.source / "plan.json")
    out = bind_root(args.directory, plan)
    stage = out / "small"
    stage.mkdir(exist_ok=True)
    shutil.copyfile(args.source / "small" / "engine.json", stage / "engine.json")
    ident = read(stage / "engine.json")["identity"]
    assert ident["world"] == 8
    index = read(args.adapter / "index.json")
    corrected = file_digest(args.adapter / "index.json")
    allowed = {f"{visit}.cached_{state}" for visit in range(48) for state in ("k", "v")}
    assert index["complete"] and index["format"] == "inkling-attention-distilled-v1"
    assert index["weights"] and set(index["weights"]) <= allowed
    weights = {}
    for key, ref in index["weights"].items():
        path = args.adapter / ref["path"]
        assert file_digest(path) == ref["sha256"]
        weights[key] = {k: v.to(args.device) for k, v in torch.load(path, weights_only=True).items()}
    original = read(args.source / "mapping.json")
    assert original["plan_sha256"] == plan["plan_sha256"]
    result = dict(plan_sha256=plan["plan_sha256"], items={})
    for job in plan["items"]:
        started = time.perf_counter()
        entry = original["items"][job["uid"]]
        old = entry["translation"]
        assert old["adapter_sha256"] == index["base_adapter"] and old["mapper_sha256"] == original["mapper_digest"]
        combined = digest([old["baseline_sha256"], corrected])
        result["mapper_digest"] = combined
        n = job["prefix_length"]
        h = job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"][:n]
        artifact = "mapped-" + digest([combined, ids, ident])
        ranks = verify_ranks(args.source / "small", entry["artifact"], ident, n, digest(ids), 8)
        receipt = dict(
            old,
            mapper_sha256=combined,
            adapter_sha256=corrected,
            adapter_format=index["format"],
            upstream_mapper_sha256=old["mapper_sha256"],
            correction_input_precision="published BF16 K/V",
        )
        new = []
        if (stage / (artifact + ".rank7.json")).exists():
            new = verify_ranks(stage, artifact, ident, n, digest(ids), 8)
        else:
            for rank, r in enumerate(ranks):
                snap = load_rank(args.source / "small", entry["artifact"], r)
                for visit, st in enumerate(snap["states"]):
                    offset = max(0, h - st["kv_start"])
                    for state in ("cached_k", "cached_v"):
                        key = f"{visit}.{state}"
                        if key not in weights:
                            continue
                        live = st["groups"][state][offset:]
                        assert live.shape[1:] == (1, 128)
                        w = {k: v[rank : rank + 1] for k, v in weights[key].items()}
                        if live.numel():
                            value = apply_head_correction(live.to(args.device, torch.float32), w).bfloat16()
                            assert value.isfinite().all()
                            live.copy_(value.cpu())
                snap["request_id"] = artifact
                snap["translation"] = copy.deepcopy(receipt)
                new.append(save_rank(stage, artifact, snap, ident, digest(ids)))
        result["items"][job["uid"]] = dict(
            artifact=artifact,
            translation=receipt,
            rank_receipts=new,
            correction_wall_seconds=time.perf_counter() - started,
        )
        atomic_write(out / "mapping.json", result)
        print(job["uid"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "directory", "adapter"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    transform(p.parse_args())
