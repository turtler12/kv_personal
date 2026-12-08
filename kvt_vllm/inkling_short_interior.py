"""Transfer one short interior span at original positions, retaining a real native head.

The target reads [:a] and [b:] natively. Only [a:b] is translated; no prompt
tokens are removed, pooled, appended or reordered. All retained native head
state rows are checked bitwise against genuine Small capture before generation.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_memory import short_evidence
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import _require

POLICY = dict(name="short-original-position-interior-v1", maximum_context_exclusive=1024,
              native_context_fraction=0.85, protect_literals=True, original_positions=True,
              full_prompt_fallback=False)


def interior_job(job, tokenizer):
    old = job["boundary"]
    ids = old["input_ids"]
    h, end = old["native_head_tokens"], job["prefix_length"]
    _require(2 < end - h < 1024, "interior route requires a short context with native neighbors")
    _, a, b = short_evidence(ids, h, end, tokenizer, POLICY["native_context_fraction"])
    _require(h < a < b < end, "selected transfer must be strictly inside original context")
    boundary = dict(old, native_head_tokens=a, mapped_context_tokens=b-a, native_suffix_tokens=len(ids)-b)
    native = (a-h) + (end-b)
    coverage = dict(native_head=[0, a], translated=[a, b], native_suffix=[b, len(ids)],
                    original_context=[h, end], native_context_tokens=native,
                    native_context_fraction=native/(end-h), translated_context_tokens=b-a,
                    donor_prefix_tokens=b, target_native_prompt_tokens=a+len(ids)-b,
                    changed_prompt=False, original_ids_sha256=digest(ids))
    extra = {k: copy.deepcopy(v) for k, v in job.items()
             if k not in {"uid", "boundary", "generation", "prefix_length", "source_artifact", "head_artifact"}}
    return pilot._job(job["uid"], boundary, copy.deepcopy(job["generation"]), **extra, interior=coverage)


def prepare(plan, tokenizer, out, expected_cases=32):
    pilot.check_plan(plan)
    _require(plan["kind"] == "quality", "interior transfer requires original quality inputs")
    originals = {v["uid"]: v for v in plan["quality"]["ledger"]["items"]}
    for job in plan["items"]:
        _require(job["boundary"] == originals[job["uid"]], "prepare from the unchanged original plan only")
    jobs = [interior_job(j, tokenizer) for j in plan["items"] if j["boundary"]["mapped_context_tokens"] < 1024]
    _require(len(jobs) == expected_cases, "unexpected short development population")
    value = pilot.freeze_plan(dict(kind="quality", quality=plan["quality"], items=jobs,
                                   source_plan_sha256=plan["plan_sha256"], interior_policy=POLICY))
    pilot.bind_root(out, value)
    atomic_write(out / "coverage.json", dict(policy=POLICY, plan_sha256=value["plan_sha256"],
                 items={j["uid"]: j["interior"] for j in jobs},
                 timing_scope="disk-staged architecture; capture, mapping and generation costs separate; no speed claim"))
    return value


def verify_native_rows(mapped, head, head_length):
    """Check every retained native K/V and convolution row at its original offset."""
    _require(mapped["signature"] == head["signature"] and mapped["rank"] == head["rank"]
             and head["prefix_length"] == head_length < mapped["prefix_length"], "native head geometry mismatch")
    rows = 0
    for target, source in zip(mapped["states"], head["states"], strict=True):
        _require(set(target["groups"]) == set(source["groups"]), "native head state groups differ")
        for key, tensor in target["groups"].items():
            offset_key = "kv_start" if key in {"cached_k", "cached_v"} else "conv_start"
            start, source_start = target[offset_key], source[offset_key]
            if start < head_length:
                _require(source_start <= start and torch.equal(tensor[:head_length-start],
                         source["groups"][key][start-source_start:head_length-source_start]),
                         "translated artifact changed a retained native head row")
                rows += head_length-start
    return rows


def audit_mapping(root, plan, info):
    report = json.loads((root / "mapping.json").read_text())
    _require(report["plan_sha256"] == plan["plan_sha256"], "foreign interior mapping")
    world, identity = info["identity"]["world"], info["identity"]
    audit = {}
    for job in plan["items"]:
        ids, a, b = job["boundary"]["input_ids"], job["boundary"]["native_head_tokens"], job["prefix_length"]
        entry = report["items"][job["uid"]]
        receipt = entry["translation"]
        _require(receipt["native_head_tokens"] == a and receipt["translated_context_tokens"] == b-a
                 and receipt["native_head_input_ids_sha256"] == digest(ids[:a])
                 and receipt["target_input_ids_sha256"] == digest(ids[:b]), "interior mapping receipt mismatch")
        heads = verify_ranks(root / "small", job["head_artifact"], identity, a, digest(ids[:a]), world)
        ranks = verify_ranks(root / "small", entry["artifact"], identity, b, digest(ids[:b]), world)
        retained = []
        for head_ref, mapped_ref in zip(heads, ranks, strict=True):
            retained.append(verify_native_rows(load_rank(root / "small", entry["artifact"], mapped_ref),
                            load_rank(root / "small", job["head_artifact"], head_ref), a))
        audit[job["uid"]] = dict(coverage=job["interior"], native_head_rank_receipts=heads,
                                  translated_rank_receipts=ranks, bitwise_native_rows_per_rank=retained)
        entry["interior"] = audit[job["uid"]]
    atomic_write(root / "mapping.json", report)
    atomic_write(root / "interior-physical-audit.json", dict(plan_sha256=plan["plan_sha256"], items=audit, complete=True))


def receiver(args, plan, root):
    """One Small load: real native heads, joint CPU mapping, actual suffix/decode."""
    from kvt_vllm.inkling_replay_batch import run

    began = time.perf_counter()
    args.arm = "big"
    args.quality_batch = args.mapped_batch = 8
    engine = pilot.open_engine(args, root / "small", plan)
    llm, info = engine
    captures = []
    completed = set()
    for job in plan["items"]:
        ids = job["boundary"]["input_ids"][:job["boundary"]["native_head_tokens"]]
        artifact = job["head_artifact"]
        started = time.perf_counter()
        intent = root / "small" / (artifact + ".intent.json")
        reused = artifact in completed
        if not reused:
            _require(not intent.exists(), "native head attempt already exists; no automatic retries")
            atomic_write(intent, dict(uid=job["uid"], input_ids_sha256=digest(ids), length=len(ids)))
            pilot.native_generate(llm, ids, {}, capture=True,
                                  transfer=dict(inkling_action="capture", inkling_artifact=artifact))
            wait_capture_receipts(root / "small", artifact, args.tp)
            completed.add(artifact)
        ranks = verify_ranks(root / "small", artifact, info["identity"], len(ids), digest(ids), args.tp)
        captures.append(dict(uid=job["uid"], artifact=artifact, native_prompt_tokens=len(ids), reused=reused,
                             capture_and_disk_wall_seconds=time.perf_counter()-started, rank_receipts=ranks))
        atomic_write(root / "small" / "capture.json", dict(plan_sha256=plan["plan_sha256"], records=captures))
    pilot.map_stage(args, plan, root)
    audit_mapping(root, plan, info)
    args.arms = ["mapped"]
    run(args, engine=engine)
    outputs = []
    for job in plan["items"]:
        record = json.loads((root / "responses" / "mapped" / (digest(job["uid"]) + ".json")).read_text())
        _require(record["status"] == "ok" and len(record["load_receipts"]) == args.tp,
                 "interior generation failed or lacks all physical rank receipts")
        outputs.append(dict(uid=job["uid"], suffix_and_decode_wall_seconds=record["batch_wall_seconds"],
                            coverage=job["interior"]))
    atomic_write(root / "receiver-complete.json", dict(complete=True, cases=len(outputs), items=outputs,
                 native_head_captures=captures, receiver_stage_wall_seconds=time.perf_counter()-began,
                 scope="Small startup, native head captures, CPU mapping/audit, suffix and decode; excludes separate Mini stage",
                 live_ttft_measured=False, full_prompt_fallback=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "receiver"])
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--directory", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--engine-config", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.command == "prepare":
        from tokenizers import Tokenizer
        prepare(plan, Tokenizer.from_file(str(args.tokenizer)), args.directory)
    else:
        _require(args.checkpoint and args.adapter and args.model and args.revision, "receiver requires real weights and joint adapter")
        args.device, args.resident, args.batch_rows = "cpu", True, 512
        receiver(args, plan, pilot.bind_root(args.directory, plan))


if __name__ == "__main__":
    main()
