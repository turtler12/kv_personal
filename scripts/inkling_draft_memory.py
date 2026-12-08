"""Attach a bounded native Mini draft to transferred memory and identical evidence-only controls."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def add_draft(job, attempt, tokenizer, limit):
    _require(
        0 < limit <= 128 and attempt["status"] == "ok" and attempt["arm"] == "small" and attempt["uid"] == job["uid"],
        "need genuine native Mini answer on this question",
    )
    original = job["replay"]["original_boundary"]
    _require(attempt["response"]["input_ids_sha256"] == original["input_ids_sha256"], "donor draft used another prompt")
    current = copy.deepcopy(job)
    bounded = attempt["raw_generation"]["token_ids"][:limit]
    # Only the capped, causal prefix of the donor response may enter the receiver prompt.
    text = tokenizer.decode(bounded, skip_special_tokens=True)
    quote = json.dumps(text, ensure_ascii=False)
    appendix = tokenizer.encode(
        "\n\nA preliminary answer from another model is quoted below. Use the source evidence to check it before answering.\n"
        + quote
        + "\n\n",
        add_special_tokens=False,
    ).ids
    qlen = original["native_suffix_tokens"]
    b = current["boundary"]
    ids = b["input_ids"]
    control = current["replay"]["compressed_input_ids"]
    _require(ids[-qlen:] == original["input_ids"][-qlen:] == control[-qlen:], "original question suffix mismatch")

    def insert(seq):
        return seq[:-qlen] + appendix + seq[-qlen:]

    def hash_text(seq):
        return hashlib.sha256(tokenizer.decode(seq, skip_special_tokens=False).encode()).hexdigest()

    ids = insert(ids)
    control = insert(control)
    b.update(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        prompt_sha256=digest([b["prompt_sha256"], appendix]),
        rendered_prompt_sha256=hash_text(ids),
        prompt_tokens=len(ids),
        native_suffix_tokens=len(ids) - job["prefix_length"],
    )
    current["replay"].update(compressed_input_ids=control, compressed_rendered_prompt_sha256=hash_text(control))
    current["donor_draft"] = dict(
        policy="first-native-mini-greedy-tokens-v1",
        budget=limit,
        tokens_used=len(bounded),
        token_ids=bounded,
        text=text,
        actual_model_revision=attempt["identity"]["model_revision"],
        input_ids_sha256=original["input_ids_sha256"],
        source_request_id=attempt["raw_generation"]["request_id"],
        inserted_receiver_tokens=len(appendix),
        scope="offline quality reuses exactly the bounded prefix; cold timing must include donor decode",
    )
    return current


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "native", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    a = p.parse_args()
    native = json.loads((a.native / "plan.json").read_text())
    source = json.loads((a.source / "plan.json").read_text())
    pilot.check_plan(native)
    pilot.check_plan(source)
    _require(native["plan_sha256"] == source["source_plan_sha256"], "original frozen panel mismatch")
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    jobs = []
    for j in source["items"]:
        record = json.loads((a.native / "responses" / "small" / (digest(j["uid"]) + ".json")).read_text())
        _require(
            record["plan_sha256"] == native["plan_sha256"] and record["generation"] == j["generation"],
            "different native generation controls",
        )
        jobs.append(add_draft(j, record, tokenizer, a.tokens))
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=source["quality"],
            items=jobs,
            source_plan_sha256=native["plan_sha256"],
            base_candidate_plan_sha256=source["plan_sha256"],
            donor_budget=a.tokens,
        )
    )
    root = pilot.bind_root(a.output, plan)
    mapping = json.loads((a.source / "mapping.json").read_text())
    _require(mapping["plan_sha256"] == source["plan_sha256"], "mismatched original mapping")
    for before, after in zip(source["items"], jobs, strict=True):
        n = before["prefix_length"]
        _require(
            n == after["prefix_length"] and before["boundary"]["input_ids"][:n] == after["boundary"]["input_ids"][:n],
            "changing the receiver suffix invalidated the mapped prefix",
        )
    (root / "small").mkdir(exist_ok=True)
    # Relative symlinks keep the artifact set relocatable when both roots are copied.
    import os

    for path in (a.source / "small").iterdir():
        if path.name == "engine.json" or (
            ".rank" in path.name and ".loaded." not in path.name and path.name.startswith("mapped-")
        ):
            target = root / "small" / path.name
            if not target.is_symlink():
                target.symlink_to(os.path.relpath(path.resolve(), target.parent.resolve()))
    mapping.update(plan_sha256=plan["plan_sha256"], reused_mapped_prefixes_from_plan=source["plan_sha256"])
    atomic_write(root / "mapping.json", mapping)


if __name__ == "__main__":
    main()
