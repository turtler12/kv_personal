"""Recompute frozen anchor long quality and same-host cold clocks from raw receipts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.inkling_linked_screen import CHECKPOINT, PLAN, baseline_records, jobs, receiver_proof_view, sha
from scripts.inkling_quality import digest

REGISTRATION = "4f764b93d98aa313d22565901da16c1521fd96416d9d6d1fee886f460603af31"


def read(path):
    return json.loads(Path(path).read_text())


def freeze(plan, tokenizer, window):
    from kvt_vllm.inkling_linked_anchors import select

    frozen = {}
    for uid, job in jobs(plan, window).items():
        actual = select(job, tokenizer)
        frozen[uid] = dict(
            donor=digest(actual["selective"]["donor_input_ids"]),
            receiver=digest(actual["boundary"]["input_ids"]),
            control=digest(actual["replay"]["compressed_input_ids"]),
            spans=actual["memory"]["native_evidence_spans"],
        )
    return dict(plan=plan, freeze=frozen, windows=[window])


def verify_long(root, tokenizer, *, write=False):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_anchors as selector
    from kvt_vllm.inkling_linked_anchor_runtime import SCOPE, implementation
    from kvt_vllm.inkling_linked_anchors import POLICY, select
    from scripts.inkling_confirmation_length import verify_stock
    from scripts.inkling_confirmation_release import SMALL_REVISION, verify_deployment
    from scripts.inkling_long_quality_score import scored_answer, verify_mapped_answer
    from scripts.inkling_selective_timing_publish import save

    root = Path(root)
    bundle, preflight = read(root / "runtime-only.json"), read(root / "preflight.json")
    window = bundle["windows"][0]
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    if window not in (131072, 262144) or freeze(bundle["plan"], tok, window) != bundle:
        raise ValueError("frozen anchor inputs differ")
    if preflight["registration_sha256"] != REGISTRATION or preflight["runtime_sha256"] != sha(
        root / "runtime-only.json"
    ):
        raise ValueError("preflight registration/input mismatch")
    for phase in ("stock", "mapped"):
        intent = read(root / (phase + "-phase-intent.json"))
        if (
            intent["preflight_sha256"] != sha(root / "preflight.json")
            or intent["started_unix"] < preflight["created_unix"]
        ):
            raise ValueError("runtime attempt predates frozen registration")
    selected = jobs(bundle["plan"], window)
    original, _historical_stock = baseline_records(
        root / "baseline", bundle["plan"], window, preflight["native_quality_receipt_sha256"]
    )
    directory = root / "profiles" / str(window) / "measurements"
    deployment, measured = read(directory / "deployment.json"), read(directory / "summary.json")
    adapter = digest([POLICY, CHECKPOINT])
    expected = {(u, a, digest([u, a]) + ".json") for u in selected for a in ("timing", "mapped", "evidence_only")}
    actual = [(r["uid"], r["arm"], r["file"]) for r in measured["records"]]
    if (
        not measured["complete"]
        or len(actual) != 9
        or set(actual) != expected
        or measured["policy"] != POLICY
        or measured["scope"] != SCOPE
        or measured["plan_sha256"] != PLAN
        or deployment["adapter_id"] != adapter
        or deployment["freeze_sha256"] != digest(bundle["freeze"])
    ):
        raise ValueError("wrong or incomplete measured candidate")
    if (
        preflight["implementation_sha256"] != implementation()
        or deployment["implementation_sha256"] != implementation()
        or any(deployment[role]["implementation_sha256"] != implementation() for role in ("mini", "small"))
        or preflight["selector_sha256"] != sha(Path(selector.__file__))
    ):
        raise ValueError("runtime/selector implementation bytes differ")
    identity = verify_deployment(dict(deployment, batch_size=1), dict(donor_policy=POLICY), mini_world=4)
    members = {}
    for p in (root / "stock-small" / str(window)).iterdir():
        name = str(p.relative_to(root))
        if p.suffix == ".json":
            members[name] = read(p)
        elif p.name.endswith(".metrics.gz"):
            members[name] = p.read_bytes()
    clocks, stock = verify_stock(members, selected, PLAN, window, deployment["small"]["hostname"])
    pairs = []
    for uid, job in selected.items():
        predicted = select(job, tok)
        frozen = bundle["freeze"][uid]
        route = dict(
            bounded_donor_ids_sha256=frozen["donor"],
            bounded_donor_tokens=len(predicted["selective"]["donor_input_ids"]),
            forced_receiver_ids_sha256=frozen["receiver"],
            forced_native_evidence_spans=frozen["spans"],
        )
        records = {a: read(directory / (digest([uid, a]) + ".json")) for a in ("timing", "mapped", "evidence_only")}
        answers = dict(native_small=original[uid]["answers"]["small"])
        for arm, record in records.items():
            if (
                record["uid"] != uid
                or record["scope"] != SCOPE
                or record["policy"] != POLICY
                or record["original_input_ids_sha256"] != job["boundary"]["input_ids_sha256"]
            ):
                raise ValueError("raw request identity differs")
            if arm != "evidence_only":
                target = verify_mapped_answer(
                    receiver_proof_view(record, deployment, timing=arm == "timing"), route, adapter
                )
                if record["deployment_sha256"] != identity or record["native_head_amortized"]:
                    raise ValueError("cold original head/model identity differs")
                routing = record["original_router"]
                if routing["route"] != "transfer":
                    raise ValueError("original router differs")
                if arm == "timing" and not 0 < routing["full_original_cpu_routing_ms"] <= record["client_ttft_ms"]:
                    raise ValueError("original router missing/uncharged")
            else:
                target = predicted["replay"]["compressed_input_ids"]
                if record["actual_target_input_ids"] != target or record["terminal"]["load_receipts"]:
                    raise ValueError("evidence-only input or injection differs")
            if arm == "timing":
                if (
                    not math.isfinite(record["client_ttft_ms"])
                    or record["client_ttft_ms"] <= 0
                    or len(record["token_ids"]) != 1
                ):
                    raise ValueError("missing actual first token clock")
            else:
                answers[arm] = scored_answer(
                    record,
                    job,
                    dict(references=original[uid]["references"]),
                    arm,
                    expected_ids=target,
                    revision=SMALL_REVISION,
                )
        native = answers["native_small"]
        # Native references are quality-only; clocks always come from this physical primary host.
        if native["raw_request"]["terminal"]["identity"]["model_revision"] != SMALL_REVISION:
            raise ValueError("native answer reference model differs")
        pairs.append(
            dict(
                uid=uid,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                source_task=job["source_task"],
                answers=answers,
                references=original[uid]["references"],
                timing=records["timing"],
                stock_client_ttft_ms=clocks[uid],
                mapped_client_ttft_ms=records["timing"]["client_ttft_ms"],
                stock_over_mapped_ttft=clocks[uid] / records["timing"]["client_ttft_ms"],
            )
        )
    means = {a: sum(r["answers"][a]["score"] for r in pairs) / 3 for a in ("native_small", "mapped", "evidence_only")}
    native_wins = sum(r["answers"]["native_small"]["score"] == 1 for r in pairs)
    retained = sum(r["answers"]["native_small"]["score"] == r["answers"]["mapped"]["score"] == 1 for r in pairs)
    nt, mt = sum(clocks.values()), sum(r["mapped_client_ttft_ms"] for r in pairs)
    summary = dict(
        format="inkling-anchor-long-v1",
        n=3,
        declared_window=window,
        plan_sha256=PLAN,
        selector_sha256=preflight["selector_sha256"],
        mapper_sha256=adapter,
        policy=POLICY,
        mean_score=means,
        mapped_minus_native_pp=100 * (means["mapped"] - means["native_small"]),
        native_full_credit_count=native_wins,
        retained_native_full_credit=retained,
        native_full_credit_retained=retained / native_wins if native_wins else None,
        timing=dict(
            stock_total_client_ttft_ms=nt,
            mapped_total_client_ttft_ms=mt,
            stock_over_mapped_total_client_ttft=nt / mt,
            same_host=True,
            hostname=stock["hostname"],
            native_scope="compiled standalone Small TP8; exact original IDs",
        ),
        cold_request_verified=True,
        pure_engine_prefill_and_prefill_to_logits_not_interchangeable=True,
        native_quality_references_only=True,
        registration_sha256=REGISTRATION,
        preflight_sha256=sha(root / "preflight.json"),
        confirmation_release_authority=False,
    )
    output = root / "quality"
    if write:
        output.mkdir(exist_ok=True)
        save(output / "summary.json", summary)
        (output / "paired.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in pairs))
    else:
        saved = [json.loads(s) for s in (output / "paired.jsonl").read_text().splitlines() if s.strip()]
        if read(output / "summary.json") != summary or saved != pairs:
            raise ValueError("saved quality/timing differs from raw evidence")
    return summary


def verify_panel64(root, tokenizer, *, write=False):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_linked_anchor_panel import SCOPE, SELECTOR, implementation
    from kvt_vllm.inkling_linked_anchors import POLICY, select
    from scripts.inkling_anchor_speed_run import ORIGINAL
    from scripts.inkling_confirmation_length import verify_stock
    from scripts.inkling_confirmation_lexical import FROZEN, verify_panel
    from scripts.inkling_score_candidate import plan_digest
    from scripts.inkling_selective_timing_publish import save

    root = Path(root)
    bundle, native = read(root / "runtime-only.json"), read(root / "native-original.json")
    preflight = read(root / "preflight.json")
    if (
        native["plan_sha256"] != ORIGINAL
        or plan_digest({k: v for k, v in native.items() if k != "plan_sha256"}) != ORIGINAL
    ):
        raise ValueError("foreign original64")
    import hashlib

    if (
        hashlib.sha256(bundle["frozen_file"].encode()).hexdigest() != FROZEN
        or bundle["linked_selector_sha256"] != SELECTOR
        or bundle["linked_policy"] != POLICY
    ):
        raise ValueError("foreign router/selector")
    if (
        preflight["runtime_sha256"] != sha(root / "runtime-only.json")
        or preflight["registration_sha256"] != REGISTRATION
    ):
        raise ValueError("panel preflight differs")
    for phase in ("stock", "mapped"):
        intent = read(root / (phase + "-phase-intent.json"))
        if (
            intent["preflight_sha256"] != sha(root / "preflight.json")
            or intent["started_unix"] < preflight["created_unix"]
        ):
            raise ValueError("panel runtime predates freeze")
    frozen = json.loads(bundle["frozen_file"])
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    selected = {j["uid"]: select(j, tok) for j in native["items"] if frozen["routes"][j["uid"]]["route"] == "transfer"}
    expected = {
        u: dict(
            donor=digest(j["selective"]["donor_input_ids"]),
            receiver=digest(j["boundary"]["input_ids"]),
            spans=j["memory"]["native_evidence_spans"],
        )
        for u, j in selected.items()
    }
    if bundle["linked_freeze"] != expected:
        raise ValueError("panel frozen physical selection differs")
    directory = root / "profiles/32768/measurements"
    deployment = read(directory / "deployment.json")
    if any(
        d["implementation_sha256"] != implementation() for d in (deployment, deployment["mini"], deployment["small"])
    ):
        raise ValueError("panel runtime implementation differs")
    attempts = [
        read(p)
        for p in directory.glob("*.json")
        if p.name not in ("deployment.json", "summary.json") and not p.name.endswith(".intent.json")
    ]
    quality = dict(donor_policy=POLICY, mapper_sha256=digest([POLICY, CHECKPOINT]), source_jobs=selected)
    timing = verify_panel(
        native,
        frozen,
        deployment,
        read(directory / "summary.json"),
        attempts,
        quality,
        require_benefit=False,
        allowed_scopes={SCOPE},
    )
    members = {}
    for p in (root / "stock-small/32768").iterdir():
        name = str(p.relative_to(root))
        if p.suffix == ".json":
            members[name] = read(p)
        elif p.name.endswith(".metrics.gz"):
            members[name] = p.read_bytes()
    clocks, stock = verify_stock(
        members,
        {j["uid"]: j for j in native["items"]},
        ORIGINAL,
        32768,
        deployment["small"]["hostname"],
        expected_count=64,
    )
    pairs = [
        dict(p, stock_native_ms=clocks[p["uid"]], stock_over_routed=clocks[p["uid"]] / p["routed_ms"])
        for p in timing["paired"]
    ]
    groups = {}
    for name in ("all", "transfer", "native"):
        rows = pairs if name == "all" else [p for p in pairs if p["route"] == name]
        total, elapsed = sum(p["stock_native_ms"] for p in rows), sum(p["routed_ms"] for p in rows)
        groups[name] = dict(
            n=len(rows), stock_total_ms=total, routed_total_ms=elapsed, stock_over_routed=total / elapsed
        )
    summary = dict(
        format="inkling-anchor-service64-v1",
        n=64,
        standalone_comparison=groups,
        colocated_comparison=timing,
        stock_deployment=stock,
        same_host=True,
        first_request_effects_retained=True,
        independent_model_initializations=True,
        cold_request_verified=True,
        confirmation_release_authority=False,
    )
    output = root / "quality"
    if write:
        output.mkdir(exist_ok=True)
        save(output / "summary.json", summary)
        (output / "paired.jsonl").write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in pairs))
    elif (
        read(output / "summary.json") != summary
        or [json.loads(s) for s in (output / "paired.jsonl").read_text().splitlines()] != pairs
    ):
        raise ValueError("panel summary differs from raw evidence")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(json.dumps(verify_long(a.root, a.tokenizer, write=a.write)))
