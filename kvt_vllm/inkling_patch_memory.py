"""Repair selected mapped global cache rows using Small on their verbatim source neighborhoods."""

import argparse
import json
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_memory import salience_spans
from kvt_vllm.inkling_evidence_replay import select_spans
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, save_rank, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import _require


def patch_spans(original, mapped_end, probe, tokenizer):
    ids = original["input_ids"]
    head = original["native_head_tokens"]
    end = head + original["mapped_context_tokens"]
    if end - head < 1024:
        return []
    _require(probe["original_ids_sha256"] == digest(ids), "foreign query salience")
    selection = select_spans(ids, head, end, tokenizer)
    selection["budget_tokens"] = min(2048, (mapped_end - head) // 5)
    return [
        [a, min(b, mapped_end)] for a, b in salience_spans(selection, probe, head, end) if min(b, mapped_end) - a >= 64
    ]


def patch_input(ids, head, a, b, warmup=128):
    _require(0 <= head <= a < b <= len(ids), "patch outside source prefix")
    warm = max(head, a - warmup)
    return ids[:head] + ids[warm:b], head + a - warm


def overwrite_global(original, patch, a, b, offset):
    _require(
        original["signature"] == patch["signature"]
        and original["rank"] == patch["rank"]
        and a < b <= original["prefix_length"]
        and offset + b - a == patch["prefix_length"],
        "patch geometry mismatch",
    )
    for spec, target, src in zip(original["signature"], original["states"], patch["states"], strict=True):
        if spec["window"] is None:
            _require(src["kv_start"] == target["kv_start"] == 0, "global position offset changed")
            for key in ("cached_k", "cached_v"):
                target["groups"][key][a:b].copy_(src["groups"][key][offset:])


def prepare(source, probes, tokenizer, out):
    base = json.loads((source / "plan.json").read_text())
    pilot.check_plan(base)
    _require(base["source_plan_sha256"] == probes["plan_sha256"], "different original frozen panel")
    originals = {j["uid"]: j for j in base["quality"]["ledger"]["items"]}
    policy = dict(name="original-position-native-global-repair-v1", warmup=128, budget=2048, fraction=0.2)
    jobs = []
    for j in base["items"]:
        uid = j["uid"]
        spans = patch_spans(originals[uid], j["prefix_length"], probes["items"].get(uid), tokenizer)
        jobs.append(dict(j, patch_spans=spans))
    p = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=base["quality"],
            items=jobs,
            source_plan_sha256=base["source_plan_sha256"],
            upstream_plan_sha256=base["plan_sha256"],
            patch_policy=policy,
        )
    )
    pilot.bind_root(out, p)


def build(cache, root, source, engine):
    llm, info = engine
    identity = info["identity"]
    world = identity["world"]
    base = json.loads((source / "mapping.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    _require(plan["upstream_plan_sha256"] == base["plan_sha256"], "foreign upstream mapped prefix")
    mapper = digest([base["mapper_digest"], plan["patch_policy"]])
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=mapper, items={})
    stage = root / "small"
    stage.mkdir(exist_ok=True)
    atomic_write(stage / "engine.json", info)
    for job in plan["items"]:
        started = time.perf_counter()
        uid = job["uid"]
        data = base["items"][uid]
        n = job["prefix_length"]
        h = job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"][:n]
        old = verify_ranks(source / "small", data["artifact"], identity, n, digest(ids), world)
        captures = []
        for a, b in job["patch_spans"]:
            fragment, offset = patch_input(ids, h, a, b, plan["patch_policy"]["warmup"])
            name = "patch-" + digest([identity, fragment])
            if not (cache / (name + ".rank0.json")).exists():
                pilot.native_generate(
                    llm, fragment, {}, capture=True, transfer=dict(inkling_action="capture", inkling_artifact=name)
                )
                wait_capture_receipts(cache, name, world)
            receipts = verify_ranks(cache, name, identity, len(fragment), digest(fragment), world)
            captures.append(
                dict(
                    start=a,
                    stop=b,
                    source_offset=offset,
                    artifact=name,
                    receipts=receipts,
                    receiver_prefill_tokens=len(fragment),
                )
            )
        dest = "mapped-" + digest([mapper, uid, ids, job["patch_spans"]])
        stats = dict(
            spans=job["patch_spans"],
            patched_document_tokens=sum(b - a for a, b in job["patch_spans"]),
            additional_small_prefill_tokens=sum(c["receiver_prefill_tokens"] for c in captures),
            native_chunk_receipts=captures,
            upstream_mapper_sha256=base["mapper_digest"],
        )
        translation = dict(data["translation"], mapper_sha256=mapper, native_patch=stats)
        ranks = []
        for r in range(world):
            snap = load_rank(source / "small", data["artifact"], old[r])
            for c in captures:
                patch = load_rank(cache, c["artifact"], c["receipts"][r])
                overwrite_global(snap, patch, c["start"], c["stop"], c["source_offset"])
            snap.update(request_id=dest, translation=translation)
            ranks.append(save_rank(stage, dest, snap, identity, digest(ids)))
        report["items"][uid] = dict(
            artifact=dest,
            translation=translation,
            rank_receipts=ranks,
            patch_stage_wall_seconds=time.perf_counter() - started,
        )
        atomic_write(root / "mapping.json", report)
    print("PATCH BUILD complete", len(report["items"]), flush=True)


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "salience", "tokenizer", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    prepare(args.source, json.loads(args.salience.read_text()), Tokenizer.from_file(str(args.tokenizer)), args.output)
