"""Prepare only an improving dense hidden candidate on existing n8 native-format caches."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_hidden_anchor import features
from kvt_vllm.inkling_hidden_local import local_positions, overlay
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_dense_hidden_fit import FORMAT_DENSE, VISITS, predictions


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def run(a):
    torch.set_num_threads(8)
    index = read(a.adapter / "index.json")
    _require(index["format"] == FORMAT_DENSE and index["complete"], "dense adapter incomplete")
    a.out.mkdir(parents=True, exist_ok=True)
    if not index["overlay_eligible"]:
        atomic_write(
            a.out / "not-prepared.json",
            dict(
                reason="frozen selected method did not improve excluded target SSE",
                adapter_sha256=file_digest(a.adapter / "index.json"),
                ratio=index["selected_ratio_to_joint"],
            ),
        )
        return
    _require(index["lineage"]["joint_sha256"] == file_digest(a.joint / "index.json"), "joint comparator changed")
    baseline, parent = read(a.base / "mapping.json"), read(a.base / "plan.json")
    source, source_plan = read(a.source / "dev-hidden/index.json"), read(a.source / "results/plan.json")
    pilot.check_plan(parent)
    pilot.check_plan(source_plan)
    _require(
        len(parent["items"]) == 8
        and source["complete"]
        and source["plan_sha256"] == source_plan["plan_sha256"]
        and parent["plan_sha256"] == baseline["plan_sha256"] == source_plan["hidden_local"]["baseline_plan_sha256"],
        "wrong original n8 plan",
    )
    small = read(a.base / "small/engine.json")
    _require(
        small["identity"]["model_revision"]
        == read(a.joint / "index.json")["design"]["target"]["revision"],
        "Small target differs",
    )
    method = index["selection"]["method"]
    _require(method in ("linear", "residual"), "baseline needs no overlay")
    weights = {}
    for key, ref in index["maps"].items():
        path = a.adapter / ref["path"]
        _require(file_digest(path) == ref["sha256"], "adapter weights changed")
        weights[key] = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    expected = {f"{v}.cached_{s}" for v in VISITS for s in ("k", "v")}
    _require(set(weights) == expected, "adapter targets differ")
    mapper = digest([baseline["mapper_digest"], file_digest(a.adapter / "index.json"), FORMAT_DENSE])
    plan = pilot.freeze_plan(
        {
            **{k: v for k, v in parent.items() if k not in ("format", "plan_sha256")},
            "dense_hidden": dict(
                parent_plan_sha256=parent["plan_sha256"],
                adapter_sha256=file_digest(a.adapter / "index.json"),
                target_visits=VISITS,
                method=method,
                original_positions=True,
                native_tail_unchanged=True,
            ),
        }
    )
    (a.out / "small").mkdir(exist_ok=True)
    shutil.copyfile(a.base / "small/engine.json", a.out / "small/engine.json")
    atomic_write(a.out / "plan.json", plan)
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=mapper, items={})
    for job in plan["items"]:
        uid = job["uid"]
        ids = job["boundary"]["input_ids"][: job["prefix_length"]]
        prior = baseline["items"][uid]
        parents = mapping.read_envelopes(a.base / "small", prior["artifact"], small["identity"], ids)
        _, _, parents = mapping._checked(parents, ids, expected_identity=small["identity"])
        ref = source["records"][uid]
        path = a.source / "dev-hidden" / ref["path"]
        _require(file_digest(path) == ref["sha256"], "native dev hidden rows changed")
        hidden = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        pos = hidden["anchors"]
        _require(
            hidden["input_ids_sha256"] == digest(ids)
            and hidden["uid"] == uid
            and hidden["length"] == len(ids)
            and pos.tolist() == local_positions(job),
            "native hidden original positions differ",
        )
        values = {}
        for key, w in weights.items():
            visit, state = key.split(".")
            v = int(visit)
            offset = int(pos[0]) - parents[0]["snapshot"]["states"][v]["kv_start"]
            original = torch.cat(
                [e["snapshot"]["states"][v]["groups"][state][offset:].flatten(1) for e in parents], 1
            ).float()
            x = features(hidden, v, state[-1], pos)
            pred = predictions(w, x, original, w["gain"])[method].bfloat16()
            _require(bool(pred.isfinite().all()), "nonfinite dense overlay")
            values[key] = pred
        updated = overlay(parents, values, pos, job["boundary"]["native_head_tokens"], target_visits=VISITS)
        artifact = "mapped-" + digest([mapper, prior["artifact"], ref["sha256"]])
        receipt = {
            **prior["translation"],
            "format": FORMAT_DENSE,
            "mapper_sha256": mapper,
            "method": method,
            "adapter_sha256": file_digest(a.adapter / "index.json"),
            "source_hidden_sha256": ref["sha256"],
            "original_positions": pos.tolist(),
            "target_visits": VISITS,
            "unmodified_states": [
                "other local K/V",
                "all global K/V",
                "all conv states",
                "native opening",
                "native suffix",
            ],
        }
        for env in updated:
            env["snapshot"].update(request_id=artifact, translation=receipt)
        info = mapping.save_translated(a.out / "small", artifact, updated)
        report["items"][uid] = dict(artifact=artifact, translation=receipt, **info)
        atomic_write(a.out / "mapping.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("adapter", "joint", "base", "source", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
