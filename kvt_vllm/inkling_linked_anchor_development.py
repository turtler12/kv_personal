"""Isolated matched development QA for frozen rare-phrase evidence selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvt_vllm import inkling_linked_anchors as selector
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as donor
from kvt_vllm.inkling_selective_development import compare_frozen_job, stage_heads
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks
from kvt_vllm.inkling_worker import _require


def verify(plan, root, native, tokenizer, opening, checkpoint, *, expected_n=32):
    from tokenizers import Tokenizer

    original = json.loads(native.read_text())
    pilot.check_plan(original)
    _require(plan["source_plan_sha256"] == original["plan_sha256"], "different originals")
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    rows = [j for j in original["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    _require(len(rows) == len(plan["items"]) == expected_n, "fixed original long population required")
    notes = []
    for job, frozen in zip(rows, plan["items"], strict=True):
        _require(job["uid"] == frozen["uid"], "case order changed")
        fresh = json.loads(json.dumps(selector.select(job, tok)))
        compare_frozen_job(frozen, fresh, uid=job["uid"], notes=notes)
        donor.validate_job(frozen)
    stage_heads(plan, opening, root / "small", checkpoint)
    atomic_write(
        root / "preparation-audit.json",
        dict(
            valid=True,
            plan_sha256=plan["plan_sha256"],
            exact_spans_and_ids=True,
            float_notes=notes,
            native_head_requests=0,
            sealed_access=False,
        ),
    )


def completion(plan, root, *, expected_n=32, posthoc=True):
    _require(len(plan["items"]) == expected_n, "wrong declared candidate population")
    capture = json.loads((root / "mini/capture.json").read_text())
    mapping = json.loads((root / "mapping.json").read_text())
    _require(
        capture["complete"] and capture["plan_sha256"] == mapping["plan_sha256"] == plan["plan_sha256"],
        "incomplete capture/map",
    )
    _require(
        set(capture["records"]) == set(mapping["items"]) == {j["uid"] for j in plan["items"]},
        "case population mismatch",
    )
    for job in plan["items"]:
        entry = mapping["items"][job["uid"]]
        source = capture["records"][job["uid"]]
        _require(
            source["input_ids"] == job["selective"]["donor_input_ids"] and source == entry["donor_capture"],
            "donor differs",
        )
        ranks = verify_ranks(
            root / "mini",
            source["artifact"],
            entry["translation"]["source_identity"],
            len(source["input_ids"]),
            digest(source["input_ids"]),
            1,
        )
        _require(ranks == source["rank_receipts"], "source physical bytes differ")
        n = job["prefix_length"]
        ranks = verify_ranks(
            root / "small",
            entry["artifact"],
            entry["translation"]["target_identity"],
            n,
            digest(job["boundary"]["input_ids"][:n]),
            8,
        )
        _require(ranks == entry["rank_receipts"], "target physical bytes differ")
        for arm in ("mapped_replay", "evidence_only"):
            row = json.loads((root / "replay-responses" / arm / (digest(job["uid"]) + ".json")).read_text())
            ids = job["boundary"]["input_ids"] if arm == "mapped_replay" else job["replay"]["compressed_input_ids"]
            _require(
                row["status"] == "ok"
                and row["actual_input_ids"] == ids
                and row["actual_input_ids_sha256"] == digest(ids)
                and row["generation"] == job["generation"]
                and row["plan_sha256"] == plan["plan_sha256"],
                "actual answer differs",
            )
            if arm == "mapped_replay":
                _require(row["mapping_receipt"] == entry and len(row["load_receipts"]) == 8, "missing mapping/load")
                for loaded in row["load_receipts"]:
                    _require(
                        loaded["rank_sha256"] == ranks[loaded["rank"]]["sha256"]
                        and loaded["prefill_complete"]
                        and loaded["prefix_length"] == n
                        and loaded["native_tokens_observed"] == len(ids) - n,
                        "incomplete actual suffix",
                    )
            else:
                _require(not row.get("load_receipts"), "evidence-only state injection")
    atomic_write(
        root / "completion.json",
        dict(
            complete=True,
            n=expected_n,
            answers=2 * expected_n,
            plan_sha256=plan["plan_sha256"],
            posthoc_development=posthoc,
            sealed_access=False,
            exact_same_evidence_control=True,
            native_baseline_requests=0,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["verify", "capture", "map", "completion"])
    for name in ("directory", "native-plan", "tokenizer", "opening", "checkpoint", "engine-config"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--expected-n", type=int, default=32)
    p.add_argument("--prospective", action="store_true")
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    root = a.directory
    plan = json.loads((root / "plan.json").read_text())
    pilot.check_plan(plan)
    _require(
        plan["selective_policy"] == selector.POLICY and plan["selector_sha256"] == file_digest(Path(selector.__file__)),
        "selector pin differs",
    )
    if a.mode == "verify":
        verify(plan, root, a.native_plan, a.tokenizer, a.opening, a.checkpoint, expected_n=a.expected_n)
    elif a.mode == "capture":
        donor.capture(a, plan, root)
    elif a.mode == "map":
        donor.map_memory(a, plan, root, policy=selector.POLICY)
    else:
        completion(plan, root, expected_n=a.expected_n, posthoc=not a.prospective)


if __name__ == "__main__":
    main()
