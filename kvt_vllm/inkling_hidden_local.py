"""Replace declared sliding K/V states using genuine causal Mini hidden inputs.

Capture all40 local source visits in one donor pass; fit initially only0/24/46.
Developer outputs retain the exact joint-window prompt, native tail, globals,
opening and all convolution states. Only declared local K/V tensors change.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_hidden_anchor import FORMAT, HiddenAnchorProjector
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

TARGETS = [0, 24, 46]


def local_positions(job):
    head, end = job["boundary"]["native_head_tokens"], job["prefix_length"]
    _require(head < end, "local repair requires genuinely mapped context")
    return list(range(max(head, end - 1023), end))


def prepare(template):
    pilot.check_plan(template)
    _require(template["kind"] == "quality" and template.get("repair_policy"), "require exact joint-window comparison")
    for job in template["items"]:
        _require(job["repair"]["input_ids_unchanged"] is True, "window comparison changed prompt")
        local_positions(job)
    body = {k: v for k, v in template.items() if k not in {"format", "plan_sha256"}}
    return pilot.freeze_plan({**body, "hidden_local": {"baseline_plan_sha256": template["plan_sha256"],
                             "adapted_target_visits": TARGETS, "selection": "predeclared early/middle/late; no heldout ranking",
                             "capture_all_local_visits": True, "native_prompt_and_tail_unchanged": True,
                             "unchanged": ["GLOBAL K/V", "other LOCAL K/V", "all conv states", "native opening"]}})


def capture(args, plan, root):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    docs = [json.loads(line) for line in args.documents.read_text().splitlines()]
    _require(len(docs) == 30 and sum(d["split"] == "train" for d in docs) == 24
             and sum(d["split"] == "select" for d in docs) == 6 and len({d["id"] for d in docs}) == 30
             and all(len(d["input_ids"]) >= 8192 for d in docs), "require original24+6 corpus")
    folders = {name: root / name for name in ("captures", "dev-hidden")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
        _require(not any(folder.iterdir()), "local hidden capture must be fresh; no automatic retries")
    maximum = max(8192, max(j["prefix_length"] for j in plan["items"]))
    engine = LLM(model=str(args.model), revision=args.revision, tensor_parallel_size=1,
                 worker_extension_cls="kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker", dtype="bfloat16",
                 kv_cache_dtype="bfloat16", enforce_eager=True, enable_prefix_caching=False,
                 async_scheduling=False, speculative_config=None, max_num_seqs=1, max_model_len=maximum + 1,
                 max_num_batched_tokens=1024, enable_chunked_prefill=True, generation_config="vllm",
                 gpu_memory_utilization=0.9, language_model_only=True, seed=42)
    geometry = engine.collective_rpc("inkling_geometry", args=(args.revision,))[0]
    visits = [s["visit"] for s in geometry["signature"] if s["window"] is not None]
    _require(len(visits) == 40 and set(TARGETS) <= set(visits), "native local source layout changed")
    training = dict(format=FORMAT, revision=args.revision, length=8192, stride=64, scope="local",
                    captured_visits=visits, records=[], complete=False, documents_sha256=file_digest(args.documents))
    dev = dict(format=FORMAT, revision=args.revision, plan_sha256=plan["plan_sha256"], records={}, complete=False)
    tasks = [("captures", row["id"], row["input_ids"][:8192], None, row["split"]) for row in docs]
    tasks += [("dev-hidden", job["uid"], job["boundary"]["input_ids"][:job["prefix_length"]], local_positions(job), None)
              for job in plan["items"]]
    for folder, uid, ids, positions, split in tasks:
        directory = folders[folder]
        atomic_write(directory / (digest(uid) + ".attempt.json"), dict(uid=uid, status="attempting", split=split,
                     input_ids_sha256=digest(ids), prefix_length=len(ids), local_visits=visits, anchors=positions))
        started = time.perf_counter()
        engine.collective_rpc("inkling_begin_anchors", args=(uid, digest(ids), len(ids), 64, args.revision, positions, visits))
        result = engine.generate([TokensPrompt(prompt_token_ids=ids)],
                                 SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False), use_tqdm=False)[0]
        _require(result.finished and list(result.prompt_token_ids) == ids, "local hidden source prompt mismatch")
        replies = engine.collective_rpc("inkling_end_anchors", args=(str(directory),))
        _require(len(replies) == 1 and replies[0]["uid"] == uid, "local source rank mismatch")
        ref = {**replies[0], "split": split, "input_ids_sha256": digest(ids), "capture_wall_seconds": time.perf_counter()-started}
        if folder == "captures":
            training["records"].append(ref)
            training["complete"] = len(training["records"]) == len(docs)
            report = training
        else:
            dev["records"][uid] = ref
            dev["complete"] = len(dev["records"]) == len(plan["items"])
            report = dev
        atomic_write(directory / "index.json", report)
        print(json.dumps(ref), flush=True)


def overlay(envelopes, predictions, positions, head, target_visits=TARGETS):
    """Copy only replaced LOCAL tensors; retain other tensor storage unchanged."""
    required = {f"{v}.{state}" for v in target_visits for state in ("cached_k", "cached_v")}
    _require(set(predictions) == required, "unexpected local adapter coverage")
    world = len(envelopes)
    result = []
    for rank, env in enumerate(envelopes):
        snap = env["snapshot"]
        states = [{**s, "groups": dict(s["groups"])} for s in snap["states"]]
        for visit in target_visits:
            spec, state = snap["signature"][visit], states[visit]
            _require(spec["window"] == 1024, "local overlay target is not sliding1024")
            start = max(head, state["kv_start"])
            _require(torch.equal(positions, torch.arange(start, snap["prefix_length"])), "local original positions mismatch")
            width = spec["heads"] * spec["head_dim"]
            for key in ("cached_k", "cached_v"):
                values = predictions[f"{visit}.{key}"]
                _require(values.dtype == torch.bfloat16 and values.shape == (len(positions), width*world), "local target shape mismatch")
                value = state["groups"][key].clone()
                value[start-state["kv_start"]:] = values[:, rank*width:(rank+1)*width].reshape(-1,spec["heads"],spec["head_dim"])
                state["groups"][key] = value
        result.append({**env, "snapshot": {**snap, "states": states}})
    return result


@torch.inference_mode()
def map_local(args, plan, root):
    baseline_plan = json.loads((args.baseline / "plan.json").read_text())
    baseline = json.loads((args.baseline / "mapping.json").read_text())
    _require(baseline_plan["plan_sha256"] == plan["hidden_local"]["baseline_plan_sha256"] == baseline["plan_sha256"],
             "foreign joint-window baseline")
    source = json.loads((root / "dev-hidden/index.json").read_text())
    _require(source["complete"] is True and source["plan_sha256"] == plan["plan_sha256"], "incomplete local hidden source")
    started = time.perf_counter()
    projector = HiddenAnchorProjector(args.adapter, device="cpu")
    _require(projector.design["adapted_target_visits"] == TARGETS and projector.design["format"] == "inkling-hidden-anchor-local-kv-v1",
             "wrong declared local experiment")
    mapper = digest([baseline["mapper_digest"], projector.index_sha256, "hidden-local-overlay-v1"])
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=mapper, items={},
                  adapter_load_and_verify_wall_seconds=time.perf_counter()-started)
    small = json.loads((args.baseline / "small/engine.json").read_text())
    for job in plan["items"]:
        started = time.perf_counter()
        ids = job["boundary"]["input_ids"][:job["prefix_length"]]
        old = baseline["items"][job["uid"]]
        original = mapping.read_envelopes(args.baseline / "small", old["artifact"], small["identity"], ids)
        _, _, original = mapping._checked(original, ids, expected_identity=small["identity"])
        ref = source["records"][job["uid"]]
        path = root / "dev-hidden" / ref["path"]
        _require(file_digest(path) == ref["sha256"], "local hidden source changed")
        record = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        _require(record["input_ids_sha256"] == digest(ids) and record["length"] == len(ids)
                 and record["anchors"].tolist() == local_positions(job), "local hidden source position/hash mismatch")
        prediction = projector.predict(record)
        _require(prediction["target"]["revision"] == small["identity"]["model_revision"], "local Small revision mismatch")
        updated = overlay(original, prediction["states"], prediction["positions"], job["boundary"]["native_head_tokens"])
        artifact = "mapped-" + digest([mapper, old["artifact"], ref["sha256"], digest(ids)])
        receipt = {**old["translation"], "format": "inkling-hidden-local-overlay-v1", "mapper_sha256": mapper,
                   "parent_mapping_sha256": digest(old), "hidden_adapter_sha256": projector.index_sha256,
                   "hidden_source_sha256": ref["sha256"], "changed_target_visits": TARGETS,
                   "changed_state_groups": ["cached_k", "cached_v"], "original_positions": local_positions(job),
                   "prompt_and_native_tail_unchanged": True, "conventional_conv_unchanged": True}
        for env in updated:
            env["snapshot"].update(request_id=artifact, translation=receipt)
        saved = mapping.save_translated(root / "results/small", artifact, updated)
        report["items"][job["uid"]] = dict(artifact=artifact, translation=receipt, **saved, donor_capture=ref,
                                           map_stage_wall_seconds=time.perf_counter()-started)
        atomic_write(root / "results/mapping.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture", "map"))
    for name in ("directory", "baseline", "adapter", "documents", "model"):
        p.add_argument("--"+name, type=Path, required=name == "directory")
    p.add_argument("--revision")
    args = p.parse_args()
    root = args.directory
    if args.command == "prepare":
        plan = prepare(json.loads((args.baseline / "plan.json").read_text()))
        pilot.bind_root(root / "results", plan)
        (root / "results/small").mkdir(exist_ok=True)
        shutil.copy2(args.baseline / "small/engine.json", root / "results/small/engine.json")
    else:
        plan = json.loads((root / "results/plan.json").read_text())
        pilot.check_plan(plan)
        if args.command == "capture":
            capture(args, plan, root)
        else:
            map_local(args, plan, root)


if __name__ == "__main__":
    main()
