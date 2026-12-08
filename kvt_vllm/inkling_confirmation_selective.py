"""Prepare arbitrary released confirmation longs with the frozen lexical selector."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_selective_development import stage_heads
from kvt_vllm.inkling_selective_donor import POLICY, selective_job
from kvt_vllm.inkling_worker import _require
from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256


def prepare(native, tokenizer, *, expected_manifest):
    pilot.check_plan(native)
    _require(native["quality"]["manifest"]["manifest_sha256"] == expected_manifest, "wrong released panel")
    _require(len(native["items"]) == 64, "confirmation requires all64 original cases")
    selected = [selective_job(j, tokenizer) for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    _require(0 < len(selected) <= 64, "no genuine transfer branch")
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=copy.deepcopy(native["quality"]),
            items=selected,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=copy.deepcopy(POLICY),
            scope="single released length-only bounded service; native short fallback before donor",
        )
    )
    routing = dict(
        native_plan_sha256=native["plan_sha256"],
        candidate_plan_sha256=plan["plan_sha256"],
        policy=copy.deepcopy(POLICY),
        minimum_context_tokens=1024,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
        by_uid={
            j["uid"]: {
                "component": "selective_long"
                if j["boundary"]["mapped_context_tokens"] >= 1024
                else "native_short_fallback",
                "original_input_ids_sha256": j["boundary"]["input_ids_sha256"],
                "original_context_tokens": j["boundary"]["mapped_context_tokens"],
            }
            for j in native["items"]
        },
        source_selection_model_forward_tokens=0,
        short_fallback_before_any_donor=True,
    )
    return plan, routing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native-plan", "tokenizer", "directory", "opening", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--release-freeze", type=Path)
    p.add_argument("--development-dry-run", action="store_true")
    a = p.parse_args()
    if not a.development_dry_run:
        _require(a.release_freeze is not None, "confirmation requires validated release freeze")
        release = json.loads(a.release_freeze.read_text())
        _require(
            release["quality_qualified"]
            and release["speed_qualified"]
            and release["sealed_manifest_sha256"] == SEALED_MANIFEST_SHA256
            and release["checkpoint_index_sha256"] == CHECKPOINT_SHA256,
            "unqualified confirmation release",
        )
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    native = json.loads(a.native_plan.read_text())
    expected = DEVELOPMENT_MANIFEST_SHA256 if a.development_dry_run else SEALED_MANIFEST_SHA256
    plan, routing = prepare(native, tokenizer, expected_manifest=expected)
    root = pilot.bind_root(a.directory, plan)
    stage_heads(plan, a.opening, root / "small", a.checkpoint)
    pilot.atomic_write(root / "routing.json", routing)
    pilot.atomic_write(
        root / "prepare-complete.json",
        dict(
            n_total=64,
            n_transfer=len(plan["items"]),
            n_native_fallback=64 - len(plan["items"]),
            development_only_dry_run=a.development_dry_run,
            no_model_queries=True,
            plan_sha256=plan["plan_sha256"],
        ),
    )
    print(
        json.dumps(dict(plan_sha256=plan["plan_sha256"], n_transfer=len(plan["items"]), no_model_queries=True)),
        flush=True,
    )


if __name__ == "__main__":
    main()
