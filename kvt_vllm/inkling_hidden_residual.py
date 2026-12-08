"""Add learned low-rank hidden corrections to the original-position joint sliding-window cache."""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_hidden_anchor import features
from kvt_vllm.inkling_hidden_local import local_positions, overlay
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def run(a):
    torch.set_num_threads(8)
    idx = read(a.adapter / "index.json")
    design = idx["design"]
    _require(
        idx["complete"]
        and design["format"] == "inkling-hidden-residual-local-v1"
        and design["hidden_index_sha256"] == file_digest(a.source / "captures/index.json")
        and design["joint_sha256"] == file_digest(a.joint / "index.json"),
        "different local residual source or parent",
    )
    baseline = read(a.base / "mapping.json")
    parent = read(a.base / "plan.json")
    pilot.check_plan(parent)
    small = read(a.base / "small/engine.json")
    _require(small["identity"]["model_revision"] == design["target"]["revision"], "target differs")
    hidden = read(a.source / "dev-hidden/index.json")
    source_plan = read(a.source / "results/plan.json")
    pilot.check_plan(source_plan)
    _require(
        hidden["complete"]
        and hidden["plan_sha256"] == source_plan["plan_sha256"]
        and parent["plan_sha256"] == source_plan["hidden_local"]["baseline_plan_sha256"] == baseline["plan_sha256"],
        "wrong sample",
    )
    visits = design["target_visits"]
    expected = {f"{v}.cached_{s}" for v in visits for s in ("k", "v")}
    _require(len(visits) == 40 and set(idx["maps"]) == expected, "incomplete local correction")
    weights = {}
    for k, r in idx["maps"].items():
        path = a.adapter / r["path"]
        _require(file_digest(path) == r["sha256"], "changed weights")
        weights[k] = torch.load(path, mmap=True, weights_only=True)
    identity = digest([baseline["mapper_digest"], file_digest(a.adapter / "index.json"), "hidden-residual-local"])
    plan = pilot.freeze_plan(
        {
            **{k: v for k, v in parent.items() if k not in ("format", "plan_sha256")},
            "hidden_residual": dict(
                parent_plan_sha256=parent["plan_sha256"],
                source_plan_sha256=source_plan["plan_sha256"],
                rank=design["rank"],
                target_visits=visits,
            ),
        }
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "small").mkdir(exist_ok=True)
    shutil.copyfile(a.base / "small/engine.json", a.out / "small/engine.json")
    atomic_write(a.out / "plan.json", plan)
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=identity, items={})
    for j in plan["items"]:
        started = time.perf_counter()
        uid = j["uid"]
        ids = j["boundary"]["input_ids"][: j["prefix_length"]]
        prior = baseline["items"][uid]
        parents = mapping.read_envelopes(a.base / "small", prior["artifact"], small["identity"], ids)
        _, sig, parents = mapping._checked(parents, ids, expected_identity=small["identity"])
        ref = hidden["records"][uid]
        path = a.source / "dev-hidden" / ref["path"]
        _require(file_digest(path) == ref["sha256"], "changed dev states")
        h = torch.load(path, mmap=True, weights_only=True)
        _require(
            h["input_ids_sha256"] == digest(ids) and h["anchors"].tolist() == local_positions(j),
            "changed original positions",
        )
        pos = h["anchors"]
        head = j["boundary"]["native_head_tokens"]
        values = {}
        for v in visits:
            for stream in ("k", "v"):
                state = "cached_" + stream
                key = f"{v}.{state}"
                w = weights[key]
                off = int(pos[0]) - parents[0]["snapshot"]["states"][v]["kv_start"]
                original = torch.cat(
                    [env["snapshot"]["states"][v]["groups"][state][off:].flatten(1) for env in parents], 1
                )
                _require(len(original) == len(pos) and sig[v]["window"] == 1024, "wrong native local window")
                if w["gain"]:
                    x = features(h, v, stream, pos)
                    delta = ((x.float() @ w["left"]) @ w["right"]) * w["gain"]
                    pred = (original.float() + delta).bfloat16()
                else:
                    pred = original
                _require(pred.isfinite().all(), "nonfinite local cache")
                values[key] = pred
        updated = overlay(parents, values, pos, head, target_visits=visits)
        artifact = "mapped-" + digest([identity, prior["artifact"], ref["sha256"], digest(ids)])
        receipt = {
            **prior["translation"],
            "format": "inkling-hidden-residual-local-v1",
            "mapper_sha256": identity,
            "parent_mapping_sha256": digest(prior),
            "fitted_adapter_sha256": file_digest(a.adapter / "index.json"),
            "source_hidden_sha256": ref["sha256"],
            "original_positions": pos.tolist(),
            "target_visits": visits,
            "unmodified_states": ["all global K/V", "all convolution state", "native opening", "native suffix"],
        }
        for env in updated:
            env["snapshot"].update(request_id=artifact, translation=receipt)
        info = mapping.save_translated(a.out / "small", artifact, updated)
        report["items"][uid] = dict(
            artifact=artifact, translation=receipt, **info, map_stage_wall_seconds=time.perf_counter() - started
        )
        atomic_write(a.out / "mapping.json", report)
        print(uid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter", "source", "joint", "base", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
