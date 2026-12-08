"""Expand wide evidence until it covers a fixed fraction of Mini's question-conditioned attention."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

from kvt_vllm.inkling_evidence_replay import merge_ranges
from kvt_vllm.inkling_pilot import bind_root, check_plan, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def coverage(spans, starts, ends, mass):
    return sum(
        p * sum(max(0, min(b, z) - max(a, x)) for a, b in spans) / (z - x)
        for x, z, p in zip(starts, ends, mass, strict=True)
    )


def expand(probe, spans, target=0.80, cap=16384, fraction=0.75):
    head, end, chunk = probe["head"], probe["end"], probe["chunk"]
    starts = list(range(head, end, chunk))
    ends = [min(end, x + chunk) for x in starts]
    _require(
        len(probe["mass"]) == 4 and all(len(m) == len(starts) and abs(sum(m) - 1) < 1e-4 for m in probe["mass"]),
        "invalid donor mass",
    )
    mass = [sum(v) / 4 for v in zip(*probe["mass"], strict=True)]
    spans = merge_ranges(spans)
    initial = coverage(spans, starts, ends, mass)
    value = initial
    budget = max(sum(b - a for a, b in spans), min(cap, int(fraction * (end - head))))
    # Mass is measured per chunk. Use density, then neighboring chunks for equal scores.
    order = sorted(range(len(starts)), key=lambda i: (-mass[i] / (ends[i] - starts[i]), i))
    for i in order:
        if value >= target:
            break
        nxt = merge_ranges([*spans, [starts[i], ends[i]]])
        if sum(b - a for a, b in nxt) <= budget and nxt != spans:
            spans = nxt
            value = coverage(spans, starts, ends, mass)
    return spans, dict(before=initial, after=value, target=target, requested_budget=budget)


def change(j, probe, tok):
    job = copy.deepcopy(j)
    mem = job["memory"]
    old = job["replay"]["original_boundary"]
    ids = old["input_ids"]
    h = old["native_head_tokens"]
    n = mem["source_length"]
    if n - h < 1024:
        return job
    _require(
        probe["original_ids_sha256"] == digest(ids) and probe["end"] == n and probe["head"] == h, "wrong donor probe"
    )
    ranges, stats = expand(probe, mem["native_evidence_spans"])
    sep = tok.encode("\n...\n", add_special_tokens=False).ids
    evidence = []
    for i, (a, b) in enumerate(ranges):
        if i:
            evidence.extend(sep)
        evidence.extend(ids[a:b])
    suffix = evidence + ids[n:]
    boundary = job["boundary"]
    prefix = boundary["input_ids"][: job["prefix_length"]]
    actual = prefix + suffix
    control = ids[:h] + suffix

    def text_hash(s):
        return hashlib.sha256(tok.decode(s, skip_special_tokens=False).encode()).hexdigest()

    boundary.update(
        input_ids=actual,
        input_ids_sha256=digest(actual),
        rendered_prompt_sha256=text_hash(actual),
        prompt_sha256=digest([old["prompt_sha256"], mem["bins"], actual]),
        prompt_tokens=len(actual),
        native_suffix_tokens=len(suffix),
    )
    mem.update(
        native_evidence_spans=ranges,
        native_evidence_tokens=sum(b - a for a, b in ranges),
        native_suffix_tokens=len(suffix),
    )
    job["coverage"] = stats
    job["replay"].update(compressed_input_ids=control, compressed_rendered_prompt_sha256=text_hash(control))
    return job


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", required=True, type=Path)
    for k in ("salience", "tokenizer", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    probes = json.loads(a.salience.read_text())
    jobs = []
    mappings = {}
    ids = {}
    sources = {}
    source_plans = []
    for root in a.sources:
        plan = json.loads((root / "plan.json").read_text())
        check_plan(plan)
        _require(plan["source_plan_sha256"] == probes["plan_sha256"], "different frozen benchmark")
        m = json.loads((root / "mapping.json").read_text())
        _require(m["plan_sha256"] == plan["plan_sha256"], "different mapped prefix")
        ids[root] = m["mapper_digest"]
        source_plans.append(plan["plan_sha256"])
        for job in plan["items"]:
            uid = job["uid"]
            _require(uid not in mappings, "duplicate item across partitions")
            jobs.append(change(job, probes["items"].get(uid), tok))
            mappings[uid] = m["items"][uid]
            sources[uid] = root
    _require(len(set(ids.values())) == 1, "different source adapters")
    result = freeze_plan(
        dict(
            kind="quality",
            quality=plan["quality"],
            items=jobs,
            source_plan_sha256=probes["plan_sha256"],
            base_candidate_plans=source_plans,
            policy=dict(name="wide-coverage-v1", target=0.8, cap=16384, max_fraction=0.75),
        )
    )
    bind_root(a.output, result)
    stage = a.output / "small"
    stage.mkdir(exist_ok=True)
    for uid, ref in mappings.items():
        parent = sources[uid] / "small"
        for f in [
            parent / "engine.json",
            *parent.glob(ref["artifact"] + ".rank*.pt"),
            *parent.glob(ref["artifact"] + ".rank*.json"),
        ]:
            dest = stage / f.name
            if not dest.exists():
                dest.symlink_to(os.path.relpath(f, stage))
    atomic_write(
        a.output / "mapping.json",
        dict(plan_sha256=result["plan_sha256"], items=mappings, mapper_digest=next(iter(ids.values()))),
    )


if __name__ == "__main__":
    main()
