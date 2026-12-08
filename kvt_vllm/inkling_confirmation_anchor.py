"""Input-only fixed lexical dispatch with the frozen repeated-anchor selector."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from kvt_vllm import inkling_linked_anchors as selector
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_selective_development import compare_frozen_job, stage_heads
from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
from scripts.inkling_lexical_route import POLICY as ROUTER
from scripts.inkling_lexical_route import route

SELECTOR = "f3f485d7a8a4f03099c6beeec56b4d6c1e27e708117278fc2652256b2582d0fe"
DEV_PLAN = "229b3504d4ca6b7ba700036522468641406d9ffbe72091951a71285a17faf4e3"
MAPPER = "a3f65d88042a68f723207f142c6d78e83c24b601f4553e3843cfeab819f8ed09"
REGISTRATION = "4f764b93d98aa313d22565901da16c1521fd96416d9d6d1fee886f460603af31"


def prepare(native, tokenizer, expected_manifest):
    _require(file_digest(Path(selector.__file__)) == SELECTOR, "frozen repeated-anchor selector changed")
    _require(digest([selector.POLICY, CHECKPOINT_SHA256]) == MAPPER, "donor/mapper policy changed")
    pilot.check_plan(native)
    _require(
        native["quality"]["manifest"]["manifest_sha256"] == expected_manifest and len(native["items"]) == 64,
        "wrong original panel",
    )
    selected, decisions = [], {}
    for original in native["items"]:
        b = original["boundary"]
        head, end = b["native_head_tokens"], original["prefix_length"]
        if end - head < ROUTER["min_context"]:
            decision = route([], [], head, end)
        else:
            evidence = lexical_evidence(b["input_ids"], head, end, tokenizer)
            decision = route(evidence["ranking"], evidence["ranges"], head, end)
            if decision["route"] == "transfer":
                selected.append(selector.select(original, tokenizer))
        decisions[original["uid"]] = dict(
            decision,
            original_input_ids_sha256=b["input_ids_sha256"],
            original_context_tokens=b["mapped_context_tokens"],
        )
    _require(0 < len(selected) <= 64, "no genuine branch on this panel")
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=copy.deepcopy(native["quality"]),
            items=selected,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=copy.deepcopy(selector.POLICY),
            selector_sha256=SELECTOR,
            routing_policy=copy.deepcopy(ROUTER),
            scope="one released repeated-anchor routed service; separate from prospective16",
        )
    )
    routing = dict(
        native_plan_sha256=native["plan_sha256"],
        candidate_plan_sha256=plan["plan_sha256"],
        policy=copy.deepcopy(ROUTER),
        by_uid=decisions,
        source_selection_model_forward_tokens=0,
        native_fallback_before_any_donor=True,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
    )
    return plan, routing


def development_check(native, tokenizer, frozen):
    _require(frozen["plan_sha256"] == DEV_PLAN, "different observed development candidate")
    pilot.check_plan(frozen)
    plan, routing = prepare(native, tokenizer, DEVELOPMENT_MANIFEST_SHA256)
    originals = {j["uid"]: j for j in frozen["items"]}
    notes = []
    for job in plan["items"]:
        compare_frozen_job(originals[job["uid"]], json.loads(json.dumps(job)), uid=job["uid"], notes=notes)
    _require(
        len(plan["items"]) == 22 and sum(r["route"] == "native" for r in routing["by_uid"].values()) == 42,
        "development dispatch is not exact22/42",
    )
    return (
        dict(
            valid=True,
            development_only=True,
            model_requests=0,
            sealed_payloads_read=False,
            original_plan_sha256=native["plan_sha256"],
            observed_anchor_plan_sha256=DEV_PLAN,
            candidate_plan_sha256=plan["plan_sha256"],
            routing_sha256=digest(routing),
            selected_job_sha256={j["uid"]: digest(j) for j in plan["items"]},
            n_transfer=22,
            n_native_fallback=42,
            selector_sha256=SELECTOR,
            mapper_sha256=MAPPER,
            float_notes=notes,
        ),
        plan,
        routing,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native-plan", "tokenizer", "directory"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("opening", "checkpoint", "release-freeze", "development-reference"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--development-dry-run", action="store_true")
    a = p.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    native = json.loads(a.native_plan.read_text())
    if a.development_dry_run:
        _require(a.development_reference is not None, "dry run requires original development-only reference")
        result, plan, routing = development_check(native, tok, json.loads(a.development_reference.read_text()))
    else:
        _require(a.release_freeze is not None, "qualified global release required before sealed preparation")
        release = json.loads(a.release_freeze.read_text())
        _require(
            release["quality_qualified"]
            and release["speed_qualified"]
            and release["registration_sha256"] == REGISTRATION
            and release["selector_sha256"] == SELECTOR
            and release["mapper_sha256"] == MAPPER
            and release["donor_policy"] == selector.POLICY
            and release["routing_policy"] == ROUTER
            and release["sealed_manifest_sha256"] == SEALED_MANIFEST_SHA256
            and release["checkpoint_index_sha256"] == CHECKPOINT_SHA256,
            "foreign/unqualified anchor release",
        )
        plan, routing = prepare(native, tok, SEALED_MANIFEST_SHA256)
        result = dict(
            n_total=64,
            n_transfer=len(plan["items"]),
            n_native_fallback=64 - len(plan["items"]),
            no_model_queries=True,
            plan_sha256=plan["plan_sha256"],
        )
    root = pilot.bind_root(a.directory, plan)
    if not a.development_dry_run:
        stage_heads(plan, a.opening, root / "small", a.checkpoint)
    pilot.atomic_write(root / "routing.json", routing)
    pilot.atomic_write(root / "prepare-complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
