"""Use a bounded Mini proposal to find verbatim evidence; only original text reaches Small."""

import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_evidence_replay import merge_ranges, terms
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require

GENERIC = set(
    "answer answers option mentioned provided question correct following context insufficient unknown information appears likely probably therefore according based model text".split()
)


def select_grounding(ids, head, end, proposal, tok, width=96, budget=384):
    query = set(terms(proposal)) - GENERIC
    if not query:
        return []
    windows = [(i, min(i + width, end)) for i in range(head, end, max(1, width // 2))]
    words = [set(terms(tok.decode(ids[a:b], skip_special_tokens=True))) for a, b in windows]
    df = collections.Counter(t for row in words for t in row)
    score = [
        sum(math.log((len(windows) + 1) / (df[t] + 0.5)) for t in row & query if df[t] / len(windows) < 0.4)
        for row in words
    ]
    spans = []
    for i in sorted(range(len(windows)), key=lambda j: (-score[j], j)):
        if score[i] <= 0:
            break
        nxt = merge_ranges([*spans, list(windows[i])])
        if sum(b - a for a, b in nxt) <= budget:
            spans = nxt
    return spans


def ground(job, donor, tok):
    job = copy.deepcopy(job)
    memory = job["memory"]
    old = job["replay"]["original_boundary"]
    ids = old["input_ids"]
    h = old["native_head_tokens"]
    n = memory["source_length"]
    _require(
        donor["uid"] == job["uid"]
        and donor["prompt_sha256"] == digest(ids)
        and donor["donor_input_ids_sha256"] == digest(ids + [200001, 200004])
        and donor["appended_channel_ids"] == [200001, 200004]
        and donor["limit"] == 32
        and len(donor["token_ids"]) <= 32,
        "foreign or unbounded proposal",
    )
    # The caller routes short contexts directly to the wide policy with no donor decode.
    long = n - h >= 1024
    spans = select_grounding(ids, h, n, donor["text"], tok) if long else []
    recomputed = memory["native_evidence_spans"]
    question = ids[n:]
    b = job["boundary"]
    prefix = b["input_ids"][: job["prefix_length"]]
    actual = b["input_ids"][job["prefix_length"] :]
    _require(actual[-len(question) :] == question, "changed question")
    appendix = []
    if spans:
        appendix = tok.encode("\n\nAdditional excerpts from the source:\n", add_special_tokens=False).ids
        for a, z in spans:
            appendix.extend(ids[a:z])
            appendix.extend(tok.encode("\n", add_special_tokens=False).ids)
        actual = actual[: -len(question)] + appendix + question

    def sha(text_ids):
        return hashlib.sha256(tok.decode(text_ids, skip_special_tokens=False).encode()).hexdigest()

    new = prefix + actual
    control = prefix[:h] + actual
    b.update(
        input_ids=new,
        input_ids_sha256=digest(new),
        rendered_prompt_sha256=sha(new),
        prompt_sha256=digest([b["prompt_sha256"], appendix]),
        prompt_tokens=len(new),
        native_suffix_tokens=len(actual),
    )
    job["replay"].update(compressed_input_ids=control, compressed_rendered_prompt_sha256=sha(control))
    union = merge_ranges([*recomputed, *spans])
    job["grounding"] = dict(
        donor_decode_steps=len(donor["token_ids"]) if long else 0,
        donor_uid=donor["uid"],
        donor_record_sha256=digest(donor) if long else None,
        additional_spans=spans,
        additional_prefill_tokens=len(appendix),
        unique_evidence_tokens=sum(z - a for a, z in union),
        proposal_given_to_receiver=False,
    )
    return job


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "output", "donors", "tokenizer"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    source = json.loads((a.source / "plan.json").read_text())
    pilot.check_plan(source)
    tok = Tokenizer.from_file(str(a.tokenizer))
    jobs = []
    for j in source["items"]:
        d = json.loads((a.donors / (digest(j["uid"]) + ".json")).read_text())
        _require(d["source_revision"] == source["quality"]["config"]["arms"]["small"]["revision"], "donor pin mismatch")
        jobs.append(ground(j, d, tok))
    out = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=source["quality"],
            items=jobs,
            source_plan_sha256=source["source_plan_sha256"],
            grounded_policy="mini-direct32-to-verbatim-evidence-long-only-v1",
            base_candidate_plan_sha256=source["plan_sha256"],
        )
    )
    pilot.bind_root(a.output, out)
    mapping = json.loads((a.source / "mapping.json").read_text())
    _require(mapping["plan_sha256"] == source["plan_sha256"], "different cached prefix")
    dest = a.output / "small"
    if not dest.exists():
        dest.symlink_to(os.path.relpath(a.source / "small", a.output), target_is_directory=True)
    atomic_write(a.output / "mapping.json", dict(mapping, plan_sha256=out["plan_sha256"]))


if __name__ == "__main__":
    main()
