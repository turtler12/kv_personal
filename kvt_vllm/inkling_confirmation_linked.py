"""Prepare the frozen lexical dispatch with linked-passage transfer on an explicitly released panel."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from kvt_vllm import inkling_linked_evidence as linked
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_linked_evidence import POLICY as DONOR_POLICY
from kvt_vllm.inkling_selective_development import stage_heads
from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
from scripts.inkling_lexical_route import POLICY, route

SELECTOR = "6cfc8e81fbab18a2df20b919f6f7add5eb0b208a675fb5b81dc552b0048711fe"


def prepare(native, tokenizer, expected_manifest):
    _require(file_digest(Path(linked.__file__)) == SELECTOR, "frozen linked selector changed")
    pilot.check_plan(native)
    _require(
        native["quality"]["manifest"]["manifest_sha256"] == expected_manifest and len(native["items"]) == 64,
        "wrong frozen released panel",
    )
    selected = []
    decisions = {}
    for original in native["items"]:
        b = original["boundary"]
        head, end = b["native_head_tokens"], original["prefix_length"]
        if end - head < POLICY["min_context"]:
            decision = route([], [], head, end)
        else:
            evidence = lexical_evidence(b["input_ids"], head, end, tokenizer)
            decision = route(evidence["ranking"], evidence["ranges"], head, end)
            if decision["route"] == "transfer":
                selected.append(linked.select(original, tokenizer))
        decisions[original["uid"]] = dict(
            decision,
            original_input_ids_sha256=b["input_ids_sha256"],
            original_context_tokens=b["mapped_context_tokens"],
        )
    _require(0 < len(selected) <= 64, "no genuine transfer branch on this panel")
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=copy.deepcopy(native["quality"]),
            items=selected,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=copy.deepcopy(DONOR_POLICY),
            linked_selector_sha256=SELECTOR,
            routing_policy=copy.deepcopy(POLICY),
            scope="single released lexical-dispatch linked-passage service",
        )
    )
    routing = dict(
        native_plan_sha256=native["plan_sha256"],
        candidate_plan_sha256=plan["plan_sha256"],
        policy=copy.deepcopy(POLICY),
        by_uid=decisions,
        source_selection_model_forward_tokens=0,
        native_fallback_before_any_donor=True,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
    )
    return plan, routing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("native-plan", "tokenizer", "directory", "opening", "checkpoint"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--release-freeze", type=Path)
    p.add_argument("--development-dry-run", action="store_true")
    a = p.parse_args()
    if not a.development_dry_run:
        _require(a.release_freeze is not None, "explicit qualified release required")
        release = json.loads(a.release_freeze.read_text())
        _require(
            release["quality_qualified"]
            and release["speed_qualified"]
            and release["routing_policy"] == POLICY
            and release["donor_policy"] == DONOR_POLICY
            and release["linked_selector_sha256"] == SELECTOR
            and release["sealed_manifest_sha256"] == SEALED_MANIFEST_SHA256
            and release["checkpoint_index_sha256"] == CHECKPOINT_SHA256,
            "unqualified or foreign lexical release",
        )
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    native = json.loads(a.native_plan.read_text())
    plan, routing = prepare(
        native, tokenizer, DEVELOPMENT_MANIFEST_SHA256 if a.development_dry_run else SEALED_MANIFEST_SHA256
    )
    root = pilot.bind_root(a.directory, plan)
    stage_heads(plan, a.opening, root / "small", a.checkpoint)
    pilot.atomic_write(root / "routing.json", routing)
    result = dict(
        n_total=64,
        n_transfer=len(plan["items"]),
        n_native_fallback=64 - len(plan["items"]),
        development_only_dry_run=a.development_dry_run,
        no_model_queries=True,
        plan_sha256=plan["plan_sha256"],
    )
    pilot.atomic_write(root / "prepare-complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
