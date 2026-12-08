"""Add trained opposite-stream corrections to a verified joint mapped prefix at its original positions."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_pilot import bind_root
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, save_rank, verify_ranks
from kvt_vllm.inkling_worker import _require
from scripts.inkling_cross_stream import cross_features
from scripts.inkling_ridge_capture import source_visits
from scripts.inkling_ridge_fit import file_digest


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def transform(a):
    torch.set_num_threads(a.threads)
    p = read(a.source / "plan.json")
    root = bind_root(a.output, p)
    stage = root / "small"
    stage.mkdir(exist_ok=True)
    mini = read(a.source / "mini/engine.json")
    small = read(a.source / "small/engine.json")
    atomic_write(stage / "engine.json", small)
    idx = read(a.adapter / "index.json")
    _require(idx["complete"] and len(idx["weights"]) == 96, "incomplete cross-stream")
    source = read(a.source / "mapping.json")
    _require(source["plan_sha256"] == p["plan_sha256"], "different upstream plan")
    aid = file_digest(a.adapter / "index.json")
    mid = digest([source["mapper_digest"], aid])
    weights = {}
    for k, r in idx["weights"].items():
        wp = a.adapter / (k + ".pt")
        _require(
            file_digest(wp) == r["sha256"] and r.get("rotate_base", False) == idx.get("rotate_base", False),
            "invalid adapter shards",
        )
        if r["gain"]:
            weights[k] = torch.load(wp, mmap=True, weights_only=True)
    result = dict(mapper_digest=mid, plan_sha256=p["plan_sha256"], items={})
    for j in p["items"]:
        entry = source["items"][j["uid"]]
        old = entry["translation"]
        _require(old["adapter_sha256"] == idx["base_adapter"], "different upstream lexical weights")
        n = j["prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        env = mapping.read_envelopes(a.source / "mini", j["source_artifact"], mini["identity"], ids)
        _, sig, env = mapping._checked(env, ids)
        ident = small["identity"]
        world = ident["world"]
        refs = verify_ranks(a.source / "small", entry["artifact"], ident, n, digest(ids), world)
        snaps = [load_rank(a.source / "small", entry["artifact"], r) for r in refs]
        target = snaps[0]["signature"]
        sl, tl = mapping._layout(sig), mapping._layout(target)
        for key, w in weights.items():
            vi, state = key.split(".")
            vi = int(vi)
            off = snaps[0]["states"][vi]["kv_start"]
            start = max(h, off)
            op = idx["weights"][key]["opposite"].split(".")[1]
            if start == n:
                continue
            neighbors = source_visits(sl, tl, vi)
            for a0 in range(start, n, 1024):
                b = min(n, a0 + 1024)
                x = torch.cat([mapping._slice(env, v, op, a0, b, "cpu") for v in neighbors], 1)
                rows = [s["states"][vi]["groups"][state][a0 - off : b - off] for s in snaps]
                native = torch.cat([r.flatten(1) for r in rows], dim=1).float()
                delta = cross_features(x, native if idx.get("rotate_base") else None) @ w
                final = (native + delta).bfloat16()
                _require(bool(final.isfinite().all()), "nonfinite corrected cache")
                for r, val in zip(rows, final.chunk(world, dim=1), strict=True):
                    r.copy_(val.reshape_as(r))
        name = "mapped-" + digest([mid, ids, ident])
        rr = []
        receipt = dict(
            old,
            mapper_sha256=mid,
            upstream_mapper_sha256=source["mapper_digest"],
            adapter_sha256=aid,
            adapter_format=idx["format"],
            cross_stream_maps=len(weights),
            rotate_base=idx.get("rotate_base", False),
        )
        for snap in snaps:
            snap.update(request_id=name, translation=receipt)
            rr.append(save_rank(stage, name, snap, ident, digest(ids)))
        result["items"][j["uid"]] = dict(artifact=name, translation=receipt, rank_receipts=rr)
        atomic_write(root / "mapping.json", result)
        print(j["uid"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "adapter", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--threads", type=int, default=6)
    transform(p.parse_args())
