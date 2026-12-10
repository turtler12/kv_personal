"""CPU-only matched late-global interventions on the frozen real dev12 inputs."""

import argparse
import importlib
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_attention_aux_map import apply_attention_correction
from kvt_vllm.inkling_hidden5_map import apply_hidden_globals
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_official_auxiliary import DiskArena
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_global_overlay import folded_overlay
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha

MODULES = {
    "affine": "kvt_vllm.inkling_small_aux_map",
    "pooled": "kvt_vllm.inkling_pooled_aux_map",
    "hidden": "kvt_vllm.inkling_hidden5_map",
}


def protected_hashes(targets, head):
    """Hash every state byte the candidate is forbidden to change."""
    import hashlib

    protected = {}
    for rank, envelope in enumerate(targets):
        for visit, state in enumerate(envelope["snapshot"]["states"]):
            for name, tensor in state["groups"].items():
                if visit in range(11, 48, 6) and name in ("cached_k", "cached_v"):
                    tensor = tensor[:head]
                raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                protected[f"{rank}/{visit}/{name}"] = hashlib.sha256(raw).hexdigest()
    return protected


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    plan, exports = read(a.plan), read(a.exports)
    pilot.check_plan(plan)
    assert exports["complete"] and len(plan["items"]) == a.expected_count
    assert read(a.inputs / "plan.json") == plan
    prior = read(a.inputs / "mapping.json")
    assert prior["plan_sha256"] == plan["plan_sha256"]
    assert set(prior["items"]) == {j["uid"] for j in plan["items"]}
    parent_recipe = read(a.inputs / "variant.json")["recipe"]
    assert parent_recipe["anchor"] == 5
    module = importlib.import_module(MODULES[a.kind])
    weights = module.AuxWeights(a.weights, "cpu")
    assert weights.anchor == 5
    rows = {row["uid"]: row for row in exports["records"]}
    folder = a.output / a.label
    folder.mkdir(parents=True, exist_ok=False)
    spec = dict(
        kind=a.kind,
        candidate_index_sha256=sha(a.weights / "index.json"),
        correction_sha256=getattr(weights, "attention_sha256", None),
        parent_recipe_digest=parent_recipe["recipe_digest"],
        source_exports_sha256=sha(a.exports),
        plan_sha256=plan["plan_sha256"],
        source_visit_limit=6,
        intended_native_small_anchor=5,
        reference_capture_anchor=17,
        changed_states="global cached_k/cached_v at visits11..47, after native opening only",
        selector=False,
        arithmetic="CPU BF16",
        timing_claim=False,
        runtime_sha256=sha(Path(module.__file__)),
        overlay_source_sha256=sha(Path(__file__)),
    )
    spec["recipe_digest"] = digest(spec)
    save(folder / "plan.json", plan)
    save(folder / "variant.json", dict(recipe=spec, oracle_only=False))
    result = dict(plan_sha256=plan["plan_sha256"], mapper_digest=prior["mapper_digest"], recipe=spec, items={})
    began = time.time()
    for job in plan["items"]:
        uid, n, head = job["uid"], job["prefix_length"], job["boundary"]["native_head_tokens"]
        ids, row, parent = job["boundary"]["input_ids"], rows[uid], prior["items"][uid]
        assert row["input_ids_sha256"] == digest(ids)
        targets = read_envelopes(a.receiver, parent["artifact"], exports["small"]["identity"], ids[:n])
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == digest(ids[:n])
        arena = DiskArena(targets, emb["embeddings"], exports["mini"]["identity"], exports["mini"]["signature"])
        arena.config["source_visit_limit"] = 6
        before = protected_hashes(targets, head)
        folded_overlay(arena, weights, head)
        extra = {}
        if a.kind == "pooled":
            extra = apply_attention_correction(arena, weights, head)
        elif a.kind == "hidden":
            extra = apply_hidden_globals(arena, weights, row["auxiliary_capture"], a.artifact_root, head)
        assert protected_hashes(targets, head) == before, "candidate changed a forbidden state or native head"
        artifact = "v4-dev-" + digest([spec["recipe_digest"], uid])
        result["items"][uid] = dict(
            artifact=artifact,
            recipe=spec,
            translation=dict(
                parent["translation"], **extra, recipe_digest=spec["recipe_digest"], protected_bytes_equal=True
            ),
            **save_translated(a.output / "small", artifact, targets),
        )
        save(folder / "mapping.json", result)
        print(a.label, uid, flush=True)
    save(
        folder / "complete.json",
        dict(
            complete=True,
            n=len(plan["items"]),
            variant=a.label,
            mapping_sha256=sha(folder / "mapping.json"),
            plan_sha256=plan["plan_sha256"],
            recipe_digest=spec["recipe_digest"],
            receiver_root=str(a.output / "small"),
            seconds=time.time() - began,
            all_protected_state_bytes_equal=True,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "exports", "inputs", "receiver", "weights", "artifact-root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--kind", choices=MODULES, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--expected-count", type=int, choices=(4, 12), default=12)
    run(p.parse_args())
