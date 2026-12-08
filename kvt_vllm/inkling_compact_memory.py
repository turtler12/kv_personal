"""Pool full-prefix Mini global cache into bounded Small memory, then read verbatim evidence."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_evidence_replay import merge_ranges, select_spans
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require
from scripts.inkling_ridge_apply import _check_index, _load_map
from scripts.inkling_ridge_capture import source_visits


def salience_spans(selection, probe, head, end):
    rows = selection["ranking"]
    count = len(rows)
    _require(
        probe["head"] == head
        and probe["end"] == end
        and probe["chunk"] == 256
        and len(probe["mass"]) == 4
        and all(len(m) == count for m in probe["mass"]),
        "unaligned salience evidence",
    )

    def ranks(values):
        order = sorted(range(count), key=lambda i: (-values[i], i))
        return {idx: rank for rank, idx in enumerate(order)}

    lexical = [r["score"] for r in rows]
    word = ranks(lexical)
    # Prevent frequent prompt-opening attention sinks in a single layer from
    # dominating the ordering. Normalize mass by source chunk width.
    layers = [ranks([m[i] / (r["range"][1] - r["range"][0]) for i, r in enumerate(rows)]) for m in probe["mass"]]
    score = [
        sum(1 / (5 + rank[i]) for rank in layers) / len(layers) + (1 / (5 + word[i]) if lexical[i] > 0 else 0)
        for i in range(count)
    ]
    budget = selection["budget_tokens"]
    tail = min(256, budget // 8)
    opening = min(64, budget // 8)
    spans = merge_ranges([[head, head + opening], [end - tail, end]])
    for i in sorted(range(count), key=lambda i: (-score[i], i)):
        proposed = merge_ranges([*spans, rows[i]["range"]])
        if sum(b - a for a, b in proposed) <= budget:
            spans = proposed
    return spans


def compact_job(job, tokenizer, slots, budget, short_fraction=0.75, salience=None):
    boundary = job["boundary"]
    ids = boundary["input_ids"]
    head, end = boundary["native_head_tokens"], job["prefix_length"]
    length = end - head
    _require(slots > 0 and budget >= 256 and 0 < short_fraction < 1 and length > 1, "invalid memory policy")
    if length < 1024:
        replay = max(1, int(length * short_fraction))
        spans = [[end - replay, end]]
        memory_end = end - replay
    else:
        selection = select_spans(ids, head, end, tokenizer, budget=budget)
        if salience is not None:
            _require(salience["original_ids_sha256"] == digest(ids), "salience from another prompt")
        spans = salience_spans(selection, salience, head, end) if salience is not None else selection["ranges"]
        memory_end = end
    count = min(slots, max(1, (memory_end - head) // 16))
    edges = [head + (memory_end - head) * i // count for i in range(count + 1)]
    bins = [[a, b] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    placeholders = [ids[b - 1] for a, b in bins]
    # Each ID names a virtual cache position; its state is pooled, not a native state for that ID.
    prefix = ids[:head] + placeholders
    appendix = []
    for i, (start, stop) in enumerate(spans):
        if i:
            appendix.extend(tokenizer.encode("\n...\n", add_special_tokens=False).ids)
        appendix.extend(ids[start:stop])
    suffix = appendix + ids[end:]
    new_ids = prefix + suffix
    control = ids[:head] + suffix

    def text_hash(tokens):
        import hashlib

        return hashlib.sha256(tokenizer.decode(tokens, skip_special_tokens=False).encode()).hexdigest()

    changed = dict(
        boundary,
        input_ids=new_ids,
        input_ids_sha256=digest(new_ids),
        mapped_context_tokens=count,
        native_suffix_tokens=len(suffix),
        prompt_tokens=len(new_ids),
        prompt_sha256=digest([boundary["prompt_sha256"], bins, new_ids]),
        rendered_prompt_sha256=text_hash(new_ids),
    )
    actual = pilot._job(job["uid"], changed, job["generation"], item_id=job["item_id"], messages=job["messages"])
    actual["replay"] = {
        "original_boundary": boundary,
        "compressed_input_ids": control,
        "compressed_rendered_prompt_sha256": text_hash(control),
    }
    actual["memory"] = {
        "bins": bins,
        "source_artifact": job["source_artifact"],
        "source_length": end,
        "source_ids_sha256": digest(ids[:end]),
        "native_evidence_spans": spans,
        "native_evidence_tokens": sum(b - a for a, b in spans),
        "original_context_tokens": length,
        "virtual_slot_ids": placeholders,
        "native_suffix_tokens": len(suffix),
        "pooling": "arithmetic mean over each half-open original position range",
    }
    if salience is not None:
        actual["memory"]["salience_sha256"] = digest(salience)
        actual["memory"]["mini_query_tokens"] = len(salience["q_positions"])
    return actual


def pool(value, bins):
    return torch.stack([value[a:b].float().mean(0) for a, b in bins])


@torch.inference_mode()
def compact_map(args):
    root, directory = args.directory, args.checkpoint
    plan = json.loads(args.plan.read_text())
    pilot.bind_root(root, plan)

    def engine(role):
        return json.loads((root / role / "engine.json").read_text())

    mini, small = engine("mini"), engine("small")
    target = [{**s, "streams": [tuple(x) for x in s["streams"]]} for s in small["signature"]]
    index = json.loads((directory / "index.json").read_text())
    provenance = index["run"]["provenance"]
    _check_index(directory, provenance)
    weights = {}
    for key, ref in index["maps"].items():
        visit, state = key.split(".")
        if target[int(visit)]["window"] is None and state in STATES[:2]:
            entry = _load_map(directory, index, key, ref)
            weights[int(visit), state] = (entry["metadata"]["map"]["source_visits"], entry["W"].to(args.device))
    _require(len(weights) == 2 * sum(s["window"] is None for s in target), "incomplete global weights")
    adapter_id = digest(["compact-global-mean-v1", digest(index), args.zero])
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=adapter_id, items={})
    for job in plan["items"]:
        started = time.perf_counter()
        m = job["memory"]
        ids = job["boundary"]["input_ids"][: job["prefix_length"]]
        original = job["replay"]["original_boundary"]["input_ids"][: m["source_length"]]
        head = job["boundary"]["native_head_tokens"]
        source = mapping.read_envelopes(root / "mini", m["source_artifact"], mini["identity"], original)
        _, sig, source = mapping._checked(source, original)
        mapping._provenance(
            provenance, mini["identity"], small["identity"], mapping._layout(sig), mapping._layout(target)
        )
        heads = mapping.read_envelopes(root / "small", job["head_artifact"], small["identity"], ids[:head])
        _, head_sig, heads = mapping._checked(heads, ids[:head], expected_identity=small["identity"])
        _require(head_sig == target, "target opening geometry mismatch")
        emb = torch.load(
            root / "mini" / (m["source_artifact"] + ".embeddings.pt"), map_location="cpu", mmap=True, weights_only=True
        )
        _require(
            emb["info"]["token_hash"] == digest(original)
            and emb["info"]["sha256"] == mapping._tensor_digest(emb["embeddings"])
            and emb["info"]["stride"] == 1
            and len(emb["embeddings"]) == len(original),
            "source embeddings differ",
        )
        bins = m["bins"]
        e = pool(emb["embeddings"].flatten(1), bins).to(args.device)
        artifact = "mapped-" + digest(
            [adapter_id, m, job["replay"]["original_boundary"]["input_ids_sha256"], small["identity"]]
        )
        world = small["identity"]["world"]
        snapshots = [
            dict(
                format=FORMAT,
                runtime=VERSION,
                rank=r,
                world=world,
                request_id=artifact,
                prefix_length=len(ids),
                signature=target,
                states=[],
            )
            for r in range(world)
        ]
        for visit, s in enumerate(target):
            ks, cs = mapping._start(s, "cached_k", len(ids)), mapping._start(s, "conv_k", len(ids))
            states = [dict(kv_start=ks, conv_start=cs, groups={}) for _ in range(world)]
            for state in STATES:
                start = ks if state in STATES[:2] else cs
                width = mapping._width(s, state)
                pred = None
                if (visit, state) in weights and not args.zero:
                    neighbors, w = weights[visit, state]
                    _require(
                        neighbors == source_visits(mapping._layout(sig), mapping._layout(target), visit),
                        "source visit mismatch",
                    )
                    rows = [
                        pool(envelope["snapshot"]["states"][v]["groups"][state].flatten(1), bins)
                        for v in neighbors
                        for envelope in source
                    ]
                    pred = (torch.cat([r.to(args.device) for r in rows] + [e], dim=1) @ w).bfloat16().cpu()
                    _require(bool(pred.isfinite().all()), "nonfinite pooled prediction")
                for rank, st in enumerate(states):
                    out = torch.zeros(len(ids) - start, width, dtype=torch.bfloat16)
                    if start < head:
                        out[: head - start].copy_(
                            mapping._slice([heads[rank]], visit, state, start, head, "cpu", replicate=True)
                        )
                    if pred is not None:
                        out[head - start :].copy_(pred[:, rank * width : (rank + 1) * width])
                    st["groups"][state] = out.reshape(-1, s["heads"], s["head_dim"]) if state in STATES[:2] else out
            for snap, st in zip(snapshots, states, strict=True):
                snap["states"].append(st)
        receipt = {
            "format": "inkling-compact-global-memory-v1",
            "mapper_sha256": adapter_id,
            "source_identity": mini["identity"],
            "target_identity": small["identity"],
            "memory": m,
            "target_input_ids_sha256": digest(ids),
            "source_rank_sha256": [env["rank_receipt"]["sha256"] for env in source],
            "active_projections": len(weights) if not args.zero else 0,
            "zero_memory_control": args.zero,
        }
        envelopes = []
        for snap in snapshots:
            snap["translation"] = receipt
            envelopes.append(dict(snapshot=snap, identity=small["identity"], prefix_sha256=digest(ids)))
        saved = mapping.save_translated(root / "small", artifact, envelopes)
        report["items"][job["uid"]] = dict(
            artifact=artifact, translation=receipt, **saved, map_stage_wall_seconds=time.perf_counter() - started
        )
        atomic_write(root / "mapping.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "map"])
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--salience", type=Path)
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--per-eval", type=int, default=1)
    p.add_argument("--skip-per-eval", type=int, default=0)
    p.add_argument("--short-fraction", type=float, default=0.75)
    p.add_argument("--zero", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.command == "map":
        compact_map(args)
        return
    from tokenizers import Tokenizer

    native = json.loads(args.plan.read_text())
    pilot.check_plan(native)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    probes = json.loads(args.salience.read_text()) if args.salience else None
    if probes:
        _require(probes["plan_sha256"] == native["plan_sha256"], "foreign salience plan")
    counts = Counter()
    items = []
    for j in native["items"]:
        task = j["boundary"]["eval_id"]
        ordinal = counts[task]
        counts[task] += 1
        if args.skip_per_eval <= ordinal < args.skip_per_eval + args.per_eval:
            probe = probes["items"][j["uid"]] if probes and j["boundary"]["mapped_context_tokens"] >= 1024 else None
            items.append(compact_job(j, tokenizer, args.slots, args.budget, args.short_fraction, probe))
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=native["quality"],
            items=items,
            source_plan_sha256=native["plan_sha256"],
            policy=dict(
                slots=args.slots,
                budget=args.budget,
                short_fraction=args.short_fraction,
                salience_policy="native-mini-qk-rrf" if probes else None,
            ),
        )
    )
    pilot.bind_root(args.directory, plan)


if __name__ == "__main__":
    main()
