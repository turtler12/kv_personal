"""Use genuine omitted-position hidden anchors with the exact wide-evidence suffix.

prepare/capture/map are separate explicit stages. capture runs Mini over the
ORIGINAL partition prefix with causal attention, never the appended replay suffix.
Some canonical partitions already contain the question. map emits the existing
eight-rank connector format for quality_round, keeping native opening and using
native evidence/suffix execution to repair initially zero local/conv state.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_hidden_anchor import FORMAT as HIDDEN_FORMAT
from kvt_vllm.inkling_hidden_anchor import HiddenAnchorProjector
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require


def prepare(template, tokenizer):
    pilot.check_plan(template)
    _require(template.get("policy", {}).get("sparse") is True,
             "require an existing genuine sparse-anchor comparison plan")
    items = []
    for job in template["items"]:
        original = job["replay"]["original_boundary"]
        ids = original["input_ids"]
        memory = job["memory"]
        head, end = original["native_head_tokens"], memory["source_length"]
        _require(end == head + original["mapped_context_tokens"] and digest(ids[:end]) == memory["source_ids_sha256"],
                 "wide evidence source prefix differs from original document")
        spans = memory["native_evidence_spans"]
        bins = memory["bins"]
        _require(all(type(a) is int and type(b) is int and head <= a < end and b == a + 1 for a, b in bins),
                 "comparison must contain actual unpooled source positions")
        selected = [a for a, _ in bins]
        _require(selected == sorted(set(selected)) and 0 < len(selected) <= template["policy"]["slots"],
                 "comparison anchor positions/budget mismatch")
        _require(all(not any(a <= p < b for a, b in spans) for p in selected), "anchor duplicates native evidence")
        suffix = job["boundary"]["input_ids"][job["prefix_length"]:]
        new_ids = ids[:head] + [ids[p] for p in selected] + suffix
        changed = dict(job["boundary"], input_ids=new_ids, input_ids_sha256=digest(new_ids),
                       mapped_context_tokens=len(selected), native_suffix_tokens=len(suffix), prompt_tokens=len(new_ids),
                       mapped_token_slice=[head, head + len(selected)],
                       prompt_sha256=digest(["hidden-anchor-memory", original["prompt_sha256"], selected, new_ids]),
                       rendered_prompt_sha256=hashlib.sha256(tokenizer.decode(new_ids, skip_special_tokens=False).encode()).hexdigest())
        actual = pilot._job(job["uid"], changed, job["generation"], item_id=job["item_id"], messages=job["messages"])
        actual["replay"] = copy.deepcopy(job["replay"])
        _require(actual["replay"]["compressed_input_ids"] == ids[:head] + suffix,
                 "wide-evidence no-cache control changed")
        actual["memory"] = {**memory, "bins": [[p, p + 1] for p in selected], "virtual_slot_ids": [ids[p] for p in selected],
                            "pooling": "genuine-preprojection-hidden-anchors-no-pooling-v1",
                            "source_anchor_positions": selected,
                            "anchor_to_virtual_position": [[p, head + i] for i, p in enumerate(selected)],
                            "source_future_lookahead": False,
                            "native_suffix_sha256": digest(suffix)}
        items.append(actual)
    return pilot.freeze_plan({"kind": "quality", "quality": template["quality"], "items": items,
                              "source_plan_sha256": template.get("source_plan_sha256"),
                              "sparse_anchor_comparison_plan_sha256": template["plan_sha256"],
                              "policy": {**template["policy"], "hidden_anchors": True,
                                         "sparse": True, "local_conv_initialization": "zero_then_native_suffix_repair"}})


def capture(args, plan, root):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    output = root / "hidden"
    output.mkdir(parents=True, exist_ok=True)
    _require(not any(output.iterdir()), "hidden dev capture must be fresh; no automatic model retries")
    maximum = max(job["memory"]["source_length"] for job in plan["items"])
    engine = LLM(model=str(args.model), revision=args.revision, tensor_parallel_size=1,
                 worker_extension_cls="kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker", dtype="bfloat16",
                 kv_cache_dtype="bfloat16", enforce_eager=True, enable_prefix_caching=False,
                 async_scheduling=False, speculative_config=None, max_num_seqs=1, max_model_len=maximum + 1,
                 max_num_batched_tokens=1024, enable_chunked_prefill=True, generation_config="vllm",
                 gpu_memory_utilization=0.9, language_model_only=True, seed=42)
    report = {"format": HIDDEN_FORMAT, "plan_sha256": plan["plan_sha256"], "records": {}, "complete": False}
    for job in plan["items"]:
        m = job["memory"]
        ids = job["replay"]["original_boundary"]["input_ids"][:m["source_length"]]
        _require(digest(ids) == m["source_ids_sha256"], "original context capture hash mismatch")
        atomic_write(output / (digest(job["uid"]) + ".attempt.json"),
                     dict(uid=job["uid"], status="attempting", input_ids_sha256=digest(ids),
                          source_length=len(ids), anchor_positions=m["source_anchor_positions"],
                          source_stops_at_original_partition=True,
                          excluded_original_suffix_tokens=len(job["replay"]["original_boundary"]["input_ids"]) - len(ids)))
        started = time.perf_counter()
        engine.collective_rpc("inkling_begin_anchors", args=(job["uid"], digest(ids), len(ids), 64, args.revision,
                                                              m["source_anchor_positions"]))
        result = engine.generate([TokensPrompt(prompt_token_ids=ids)],
                                 SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False), use_tqdm=False)[0]
        _require(result.finished and list(result.prompt_token_ids) == ids, "hidden developer input mismatch")
        records = engine.collective_rpc("inkling_end_anchors", args=(str(output),))
        _require(len(records) == 1 and records[0]["uid"] == job["uid"], "hidden developer rank mismatch")
        report["records"][job["uid"]] = {**records[0], "capture_wall_seconds": time.perf_counter() - started,
                                        "scope": "real original-context Mini forward + hooks + file/hash costs"}
        report["complete"] = len(report["records"]) == len(plan["items"])
        atomic_write(output / "index.json", report)
        print(json.dumps(report["records"][job["uid"]]), flush=True)


def snapshots(predictions, heads, signature, prefix_length, head, world, artifact):
    """Preserve actual native opening, populate only GLOBAL transferred K/V."""
    required = {f"{visit}.{state}" for visit, spec in enumerate(signature) if spec["window"] is None for state in STATES[:2]}
    _require(set(predictions) == required, "hidden maps must cover exactly GLOBAL K/V")
    result = [dict(format=FORMAT, runtime=VERSION, rank=rank, world=world, request_id=artifact,
                   prefix_length=prefix_length, signature=signature, states=[]) for rank in range(world)]
    for visit, spec in enumerate(signature):
        ks, cs = mapping._start(spec, "cached_k", prefix_length), mapping._start(spec, "conv_k", prefix_length)
        states = [dict(kv_start=ks, conv_start=cs, groups={}) for _ in range(world)]
        for state in STATES:
            start = ks if state in STATES[:2] else cs
            width = mapping._width(spec, state)
            predicted = predictions.get(f"{visit}.{state}")
            if predicted is not None:
                _require(start == 0 and predicted.shape == (prefix_length - head, width * world)
                         and predicted.dtype == torch.bfloat16, "hidden global target geometry mismatch")
            for rank, st in enumerate(states):
                value = torch.zeros((prefix_length - start, width), dtype=torch.bfloat16)
                if start < head:
                    value[:head-start] = mapping._slice([heads[rank]], visit, state, start, head, "cpu", replicate=True)
                if predicted is not None:
                    value[head-start:] = predicted[:, rank*width:(rank+1)*width]
                st["groups"][state] = value.reshape(-1, spec["heads"], spec["head_dim"]) if state in STATES[:2] else value
        for snapshot, st in zip(result, states, strict=True):
            snapshot["states"].append(st)
    return result


@torch.inference_mode()
def map_memory(args, plan, root):
    capture_index = json.loads((root / "hidden/index.json").read_text())
    _require(capture_index["complete"] is True and capture_index["plan_sha256"] == plan["plan_sha256"],
             "incomplete/foreign developer hidden capture")
    small = json.loads((root / "small/engine.json").read_text())
    target = [{**s, "streams": [tuple(pair) for pair in s["streams"]]} for s in small["signature"]]
    adapter_sha = file_digest(args.adapter / "index.json")
    adapter_id = digest(["genuine-hidden-global-anchors-v1", adapter_sha])
    started_load = time.perf_counter()
    projector = HiddenAnchorProjector(args.adapter, device=args.device)
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=adapter_id, items={},
                  adapter_load_and_verify_wall_seconds=time.perf_counter() - started_load)
    for job in plan["items"]:
        started = time.perf_counter()
        ref = capture_index["records"][job["uid"]]
        path = root / "hidden" / ref["path"]
        _require(file_digest(path) == ref["sha256"], "developer hidden artifact changed")
        record = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        m = job["memory"]
        _require(record["input_ids_sha256"] == m["source_ids_sha256"] and record["length"] == m["source_length"]
                 and record["anchors"].tolist() == m["source_anchor_positions"], "hidden source positions/prefix mismatch")
        predicted = projector.predict(record)
        _require(predicted["target"]["revision"] == small["identity"]["model_revision"], "hidden Small revision mismatch")
        ids = job["boundary"]["input_ids"][:job["prefix_length"]]
        head = job["boundary"]["native_head_tokens"]
        heads = mapping.read_envelopes(root / "small", job["head_artifact"], small["identity"], ids[:head])
        _, signature, heads = mapping._checked(heads, ids[:head], expected_identity=small["identity"])
        _require(signature == target, "native opening layout mismatch")
        artifact = "mapped-" + digest([adapter_id, m, record["input_ids_sha256"], small["identity"]])
        states = snapshots(predicted["states"], heads, target, len(ids), head, small["identity"]["world"], artifact)
        receipt = dict(format="inkling-hidden-global-memory-v1", mapper_sha256=adapter_id,
                       hidden_adapter_index_sha256=adapter_sha, source_identity=record["identity"],
                       target_identity=small["identity"], memory=m, source_hidden_sha256=ref["sha256"],
                       source_input_ids_sha256=record["input_ids_sha256"], target_input_ids_sha256=digest(ids),
                       source_context_forward_tokens=record["length"], source_future_lookahead=False,
                       local_conv_initialization="zero_then_native_suffix_repair", active_projections=len(predicted["states"]))
        envelopes = []
        for state in states:
            state["translation"] = receipt
            envelopes.append(dict(snapshot=state, identity=small["identity"], prefix_sha256=digest(ids)))
        saved = mapping.save_translated(root / "small", artifact, envelopes)
        report["items"][job["uid"]] = dict(artifact=artifact, translation=receipt, **saved,
                                           donor_capture=ref, map_stage_wall_seconds=time.perf_counter() - started)
        atomic_write(root / "mapping.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "capture", "map"])
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--template", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--opening", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.command == "prepare":
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        plan = prepare(json.loads(args.template.read_text()), tokenizer)
        root = pilot.bind_root(args.directory, plan)
        (root / "small").mkdir(exist_ok=True)
        names = {"engine.json"}
        for job in plan["items"]:
            for rank in range(8):
                names.update(f"{job['head_artifact']}.rank{rank}{suffix}" for suffix in (".json", ".pt"))
        for name in names:
            shutil.copy2(args.opening / name, root / "small" / name)
    else:
        plan = json.loads((args.directory / "plan.json").read_text())
        root = pilot.bind_root(args.directory, plan)
        if args.command == "capture":
            capture(args, plan, root)
        else:
            map_memory(args, plan, root)


if __name__ == "__main__":
    main()
