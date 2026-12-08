"""Predeclared, one-attempt skim12 remaining28 release and completion audits.

This development-only gate has no timing or confirmation authority. Existing
long4 requests are never repeated; generation uses matched8/8 batches and the
last4/4 on identical frozen original questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

INITIAL = "adcf1e6b1120e29bc95fb7021d41f3ae0cdd531bb7c0bc9a32324be0f1ecf833"
REMAINING = "96abf21c10399f8bc628146e69a101b94202e7bd254ed97432169e6f98c21380"
MAPPER = "601449bf94fd9014f7982790ff6c59285d4ac71466ae1e7111102df3a6ae108e"
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
RULE = dict(
    minimum_mapped_mean=0.625,
    native_small_full_credit_cases=3,
    minimum_retained_native_full_credit=2,
    require_valid_same_evidence_control=True,
    same_policy_timing_is_independent=True,
    no_confirmation_authority=True,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def check_plan(plan, pin=None):
    if plan["plan_sha256"] != digest({k: v for k, v in plan.items() if k != "plan_sha256"}) or (
        pin and plan["plan_sha256"] != pin
    ):
        raise ValueError("frozen input plan changed")


def predeclare(native, initial, remaining):
    check_plan(native)
    check_plan(initial, INITIAL)
    check_plan(remaining, REMAINING)
    a = {j["uid"] for j in initial["items"]}
    b = {j["uid"] for j in remaining["items"]}
    long = {j["uid"] for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024}
    if len(a) != 4 or len(b) != 28 or a & b or a | b != long or len(native["items"]) != 64:
        raise ValueError("initial4 and remaining28 are not exact disjoint32 long cases")
    originals = {j["uid"]: j for j in native["items"]}
    for plan in (initial, remaining):
        if (
            plan["source_plan_sha256"] != native["plan_sha256"]
            or plan["selective_policy"] != initial["selective_policy"]
        ):
            raise ValueError("foreign source or skim policy")
        for job in plan["items"]:
            old = originals[job["uid"]]
            if job["replay"]["original_boundary"] != old["boundary"] or job["generation"] != old["generation"]:
                raise ValueError("changed original question or generation budget")
    body = dict(
        format="inkling-skim12-expansion-freeze-v1",
        rule=RULE,
        initial_plan_sha256=INITIAL,
        remaining_plan_sha256=REMAINING,
        mapper_sha256=MAPPER,
        checkpoint_sha256=CHECKPOINT,
        native_plan_sha256=native["plan_sha256"],
        excluded_initial_uids=[j["uid"] for j in initial["items"]],
        new_uids=[j["uid"] for j in remaining["items"]],
        new_long_model_cases=28,
        total_long_cap=32,
        source_requests_per_case=2,
        source_depths=[12, 48],
        full_depth_input_limit=2048,
        mapped_batch=8,
        control_batch=8,
        expected_batch_sizes=[8, 8, 8, 4],
        all_original_prompts_unchanged_in_ledger=True,
        sealed_access=False,
        service_routes={
            j["uid"]: dict(
                route="native_small_reference" if j["uid"] not in long else "skim12_transfer",
                original_input_ids_sha256=j["boundary"]["input_ids_sha256"],
            )
            for j in native["items"]
        },
    )
    return dict(body, freeze_sha256=digest(body))


def verified_rows(directory):
    directory = Path(directory)
    if (
        not (directory / "status.json").is_file()
        or json.loads((directory / "status.json").read_text()).get("stage") != "complete"
    ):
        return None
    receipt = json.loads((directory / "verified.json").read_text())
    if not receipt.get("readback_verified"):
        raise ValueError("official paired QA has no successful readback")
    for name in ("summary.json", "paired.jsonl"):
        if receipt["files"][name] != sha(directory / name):
            raise ValueError("official result SHA mismatch")
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("n") != 4 or summary.get("fully_scored") is not True:
        raise ValueError("require all four officially scored results")
    rows = [json.loads(x) for x in (directory / "paired.jsonl").read_text().splitlines() if x.strip()]
    return rows, dict(
        directory=str(directory),
        verified_sha256=sha(directory / "verified.json"),
        paired_sha256=sha(directory / "paired.jsonl"),
        summary_sha256=sha(directory / "summary.json"),
    )


def evaluate(initial, freeze, mapped, control):
    from scripts.inkling_score_candidate import skim_work

    check_plan(initial, INITIAL)
    if (
        freeze["freeze_sha256"] != digest({k: v for k, v in freeze.items() if k != "freeze_sha256"})
        or freeze["rule"] != RULE
    ):
        raise ValueError("expansion rule changed")
    expected = {j["uid"]: j for j in initial["items"]}

    def indexed(rows):
        out = {r["uid"]: r for r in rows}
        if len(rows) != 4 or set(out) != set(expected):
            raise ValueError("wrong official long4 population")
        return out

    m, c = indexed(mapped), indexed(control)
    scores = []
    native_full = []
    retained = []
    for uid, job in expected.items():
        original = job["replay"]["original_boundary"]
        rows = m[uid]["answers"], c[uid]["answers"]
        for paired in rows:
            for arm in ("big", "mapped"):
                r = paired[arm]
                if (
                    r["status"] != "ok"
                    or r["score_status"] != "scored"
                    or not isinstance(r["score"], (float, int))
                    or not math.isfinite(r["score"])
                    or not 0 <= r["score"] <= 1
                    or r["original_input_ids_sha256"] != original["input_ids_sha256"]
                ):
                    raise ValueError("invalid score or foreign original tokens")
        if rows[0]["big"] != rows[1]["big"]:
            raise ValueError("mapped/control native reference differs")
        for pair, arm, ids in [
            (rows[0], "mapped_replay", job["boundary"]["input_ids"]),
            (rows[1], "evidence_only", job["replay"]["compressed_input_ids"]),
        ]:
            row = pair["mapped"]
            record = row["runtime_attempt"]
            if (
                row["source_plan_sha256"] != INITIAL
                or row["variant"] != arm
                or row["actual_input_ids"] != ids
                or record["actual_input_ids"] != ids
                or record["plan_sha256"] != INITIAL
                or record["generation"] != job["generation"]
                or record["status"] != "ok"
            ):
                raise ValueError("official answer does not bind frozen actual evidence/question")
        record = rows[0]["mapped"]["runtime_attempt"]
        translation = record["mapping_receipt"]["translation"]
        if translation["mapper_sha256"] != MAPPER:
            raise ValueError("foreign loaded mapper")
        skim_work(job, record, original)
        loads = record["load_receipts"]
        if sorted(x["rank"] for x in loads) != list(range(8)) or any(not x["prefill_complete"] for x in loads):
            raise ValueError("missing successful receiver rank receipt")
        scores.append(rows[0]["mapped"]["score"])
        if rows[0]["big"]["score"] == 1:
            native_full.append(uid)
            if rows[0]["mapped"]["score"] == 1:
                retained.append(uid)
    if len(native_full) != 3:
        raise ValueError("frozen native full-credit population changed")
    mean = sum(scores) / 4
    return dict(
        passed=mean >= RULE["minimum_mapped_mean"] and len(retained) >= 2,
        mapped_mean=mean,
        native_full_credit_uids=native_full,
        retained_native_full_credit_uids=retained,
        rule=RULE,
        freeze_sha256=freeze["freeze_sha256"],
        initial_plan_sha256=INITIAL,
        remaining_plan_sha256=REMAINING,
        mapper_sha256=MAPPER,
        new_model_requests=0,
        timing_release=False,
        confirmation_release=False,
    )


def wait_gate(config, root):
    config = json.loads(Path(config).read_text())
    root = Path(root)
    initial = json.loads((root / "initial-long4.json").read_text())
    freeze = json.loads((root / "results/expansion-freeze.json").read_text())
    while True:
        mapped = verified_rows(config["mapped_quality"])
        control = verified_rows(config["control_quality"])
        if mapped is not None and control is not None:
            verdict = evaluate(initial, freeze, mapped[0], control[0])
            verdict.update(mapped_official_receipt=mapped[1], control_official_receipt=control[1])
            save(root / "quality-gate.json", verdict)
            save(root / "results/expansion-release.json", verdict)
            return verdict["passed"]
        save(root / "status.json", dict(stage="waiting_for_verified_initial4_expansion_gate", new_model_requests=0))
        time.sleep(30)


def recheck(root):
    root = Path(root)
    gate = json.loads((root / "quality-gate.json").read_text())
    freeze = json.loads((root / "results/expansion-freeze.json").read_text())
    if not gate["passed"] or gate["rule"] != RULE or gate["freeze_sha256"] != freeze["freeze_sha256"]:
        raise ValueError("missing successful frozen expansion decision")
    for role in ("mapped", "control"):
        receipt = gate[role + "_official_receipt"]
        current = verified_rows(receipt["directory"])
        if current is None or current[1] != receipt:
            raise ValueError("official quality evidence changed since release")
    return gate


def verify(root, native_path, early_path, tokenizer_path):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_skim_donor import validate_inputs

    root = Path(root)
    native = json.loads(Path(native_path).read_text())
    early = json.loads(Path(early_path).read_text())
    initial = json.loads((root / "initial-long4.json").read_text())
    plan = json.loads((root / "results/plan.json").read_text())
    freeze = json.loads((root / "results/expansion-freeze.json").read_text())
    if predeclare(native, initial, plan) != freeze:
        raise ValueError("frozen expansion predeclaration changed")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    audit = validate_inputs(plan, native, early, tokenizer)
    save(root / "results/runtime-planning-audit.json", audit)


def completed(root):
    from kvt_vllm.inkling_selective_donor import validate_job
    from kvt_vllm.inkling_skim_donor import POLICY, source_cost_receipt
    from kvt_vllm.inkling_transfer import verify_ranks

    root = Path(root)
    plan = json.loads((root / "plan.json").read_text())
    check_plan(plan, REMAINING)
    captures = json.loads((root / "mini/capture.json").read_text())
    mapping = json.loads((root / "mapping.json").read_text())
    expected = {j["uid"] for j in plan["items"]}
    if (
        not captures["complete"]
        or captures["plan_sha256"] != REMAINING
        or mapping["plan_sha256"] != REMAINING
        or set(captures["records"]) != expected
        or set(mapping["items"]) != expected
        or mapping["mapper_digest"] != MAPPER
    ):
        raise ValueError("incomplete28 genuine source/mapping set")
    results = {}
    for position, job in enumerate(plan["items"]):
        validate_job(job)
        entry = mapping["items"][job["uid"]]
        source = captures["records"][job["uid"]]
        costs = source_cost_receipt(job, source, POLICY)
        if any(entry["translation"].get(k) != v for k, v in costs.items()):
            raise ValueError("lost true source work proof")
        source_ranks = verify_ranks(
            root / "mini",
            source["artifact"],
            entry["translation"]["source_identity"],
            len(source["input_ids"]),
            digest(source["input_ids"]),
            entry["translation"]["source_identity"]["world"],
        )
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        receipts = verify_ranks(
            root / "small", entry["artifact"], entry["translation"]["target_identity"], len(prefix), digest(prefix), 8
        )
        for arm in ("mapped_replay", "evidence_only"):
            rec = json.loads((root / "replay-responses" / arm / (digest(job["uid"]) + ".json")).read_text())
            ids = job["boundary"]["input_ids"] if arm == "mapped_replay" else job["replay"]["compressed_input_ids"]
            if (
                rec["status"] != "ok"
                or rec["plan_sha256"] != REMAINING
                or rec["generation"] != job["generation"]
                or rec["actual_input_ids"] != ids
                or rec["actual_input_ids_sha256"] != digest(ids)
                or rec["batch_size"] != (8 if position < 24 else 4)
            ):
                raise ValueError("receiver answer/input/batch proof differs")
            if arm == "mapped_replay":
                if rec["mapping_receipt"] != entry or sorted(x["rank"] for x in rec["load_receipts"]) != list(range(8)):
                    raise ValueError("receiver lacks actual mapped rank receipts")
                for load in rec["load_receipts"]:
                    if (
                        not load["prefill_complete"]
                        or load["rank_sha256"] != receipts[load["rank"]]["sha256"]
                        or load["prefix_sha256"] != digest(prefix)
                        or load["prefix_length"] != len(prefix)
                    ):
                        raise ValueError("receiver physical rank load differs")
        results[job["uid"]] = dict(
            source_request_id=source["request_id"],
            skim_request_id=source["skim"]["request_id"],
            mapped_rank_sha256=[r["sha256"] for r in receipts],
            source_rank_sha256=[r["sha256"] for r in source_ranks],
            batch_size=8 if position < 24 else 4,
        )
    save(
        root / "completion-audit.json",
        dict(
            complete=True,
            n=28,
            plan_sha256=REMAINING,
            items=results,
            mapped_batch_sizes=[8, 8, 8, 4],
            control_batch_sizes=[8, 8, 8, 4],
            no_initial4_repeats=True,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["wait", "check", "verify", "complete"])
    for n in ("directory", "config", "native", "early", "tokenizer"):
        p.add_argument("--" + n, type=Path)
    a = p.parse_args()
    if a.command == "wait":
        raise SystemExit(0 if wait_gate(a.config, a.directory) else 3)
    if a.command == "check":
        recheck(a.directory)
    elif a.command == "verify":
        verify(a.directory, a.native, a.early, a.tokenizer)
    else:
        completed(a.directory)


if __name__ == "__main__":
    main()
