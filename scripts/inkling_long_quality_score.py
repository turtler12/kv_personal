"""Offline three-arm and forced-diagnostic QA for the frozen generated long9 screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from pathlib import Path

from kvt.scoring.ruler import ruler_score
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, MINI_REVISION, SMALL_REVISION, sha
from scripts.inkling_confirmation_run import R2, publish_file, read, save
from scripts.inkling_long_quality_inputs import TASKS, WINDOWS, specification
from scripts.inkling_quality import digest

PLAN = "9b61928fe8b607a06afca2efd1d12d077db15d881195fc6d15b3244daa69a29c"
ROUTES = "cb8370f6571efa10f75c19d5c49dffae4107a6d5f10823da1e2a33e20b9ea049"


def load_archive(root):
    receipt = read(root / "verified.json")
    archive = root / "long9-evidence.tar.gz"
    if not receipt["readback_verified"] or sha(archive) != receipt["sha256"]:
        raise ValueError("long9 archive is not verified")
    members = {}
    hashes = {}
    seen = set()
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            if (
                not member.isfile()
                or member.name in seen
                or Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
            ):
                raise ValueError("unsafe or repeated archive member")
            seen.add(member.name)
            if member.name.endswith(".json"):
                data = stream.extractfile(member).read()
                hashes[member.name] = hashlib.sha256(data).hexdigest()
                members[member.name] = json.loads(data)
                if member.name in receipt["files"] and receipt["files"][member.name] != hashes[member.name]:
                    raise ValueError("source member SHA mismatch")
    manifest = members["offline-scoring/input-manifest.json"]
    if (
        hashes["offline-scoring/input-manifest.json"] != members["quality-gate.json"]["input_manifest_sha256"]
        or manifest["files"]["references.json"] != hashes["offline-scoring/references.json"]
    ):
        raise ValueError("gold references were not pinned by the pre-query input manifest")
    return members, receipt, hashes


def scored_answer(record, job, ref, arm, *, expected_ids, revision):
    terminal = record["terminal"]
    response = terminal["response"]
    tokens = terminal["token_ids"]
    if (
        record["uid"] != job["uid"]
        or record["status"] != "ok"
        or record["client_ttft_ms"] is not None
        or terminal["client_ttft_ms"] is not None
        or terminal["identity"]["model_revision"] != revision
        or terminal["actual_input_ids"] != expected_ids
        or terminal["actual_input_ids_sha256"] != digest(expected_ids)
        or response["input_ids_sha256"] != digest(expected_ids)
        or response["raw_output_ids"] != tokens
        or response["gen_tokens"] != len(tokens)
        or not 0 < len(tokens) <= 128
        or response["finish"] not in ("stop", "length")
    ):
        raise ValueError("answer lacks exact input/model/raw-output/finish proof")
    score = ruler_score(response["text"], ref["references"], job["source_task"])
    return dict(
        uid=job["uid"],
        arm=arm,
        answer=response["text"],
        reasoning=response.get("reasoning"),
        raw_output_ids=tokens,
        raw_output_text=response["raw_output_text"],
        finish=response["finish"],
        generation_cap=128,
        cap_reached=response["finish"] == "length",
        reference_metric_score=score,
        score=score if response["finish"] == "stop" and not response.get("looped", False) else 0.0,
        scorer="repository RULER harness; canonical ruler_score final text, non-stop/looped score0",
        raw_request=record,
    )


def verify_mapped_answer(record, frozen, mapper_sha256, *, prefix_length=44, source_world=4):
    if type(prefix_length) is not int or prefix_length not in (16, 44):
        raise ValueError("unsupported frozen receiver prefix")
    if type(source_world) is not int or source_world not in (1, 4):
        raise ValueError("unsupported actual source world")
    target = record["actual_target_input_ids"]
    capture = record["capture"]
    donor = record["selective"]["donor_input_ids"]
    terminal = record["terminal"]
    if (
        record["translation"]["mapper_sha256"] != mapper_sha256
        or digest(donor) != frozen["bounded_donor_ids_sha256"]
        or len(donor) != frozen["bounded_donor_tokens"]
        or len(donor) > 2048
        or capture["source_prompt_tokens"] != len(donor)
        or capture["original_full_prompt_forwarded"]
        or record["translation"]["source_total_forward_tokens"] != len(donor)
        or digest(target) != frozen["forced_receiver_ids_sha256"]
        or record["memory"]["native_evidence_spans"] != frozen["forced_native_evidence_spans"]
    ):
        raise ValueError("answer changed frozen bounded donor/evidence")
    proofs = capture["actual_qkv_proofs"]
    loaded = terminal["load_receipts"]
    if sorted(p["rank"] for p in proofs) != list(range(source_world)) or sorted(p["rank"] for p in loaded) != list(
        range(8)
    ):
        raise ValueError("missing physical source or target rank")
    for p in proofs:
        if (
            p["length"] != len(donor)
            or p["input_ids_sha256"] != digest(donor)
            or p["selection_used_attention"]
            or not p["visits"]
        ):
            raise ValueError("source proof belongs to another donor")
        for visit in p["visits"]:
            ranges = p["ranges"][str(visit)]
            if (
                ranges[0][0] != 0
                or ranges[-1][1] != len(donor)
                or any(a[1] != b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True))
            ):
                raise ValueError("source proof contains gaps or duplicate positions")
    for p in loaded:
        suffix = len(target) - prefix_length
        if (
            p["identity"] != terminal["identity"]
            or p["prefix_length"] != prefix_length
            or p["prefix_sha256"] != digest(target[:prefix_length])
            or p["prompt_length"] != len(target)
            or not p["prefill_complete"]
            or any(
                p[k] != suffix for k in ("native_tokens_expected", "native_tokens_scheduled", "native_tokens_observed")
            )
        ):
            raise ValueError("receiver did not restore the genuine prefix and compute full suffix")
        position = prefix_length
        for i, chunk in enumerate(p["native_prefill_chunks"]):
            if (
                chunk["start"] != position
                or chunk["stop"] <= position
                or chunk["scheduled"] != chunk["observed"]
                or chunk["scheduled"] != chunk["stop"] - position
                or chunk["restored_prefix"] != (i == 0)
            ):
                raise ValueError("receiver proof has a gap or repeated native work")
            position = chunk["stop"]
        if position != len(target):
            raise ValueError("receiver suffix incomplete")
    return target


def score_members(members):
    bundle = members["runtime-only.json"]
    plan = bundle["plan"]
    frozen = bundle["routes"]
    index = bundle["index"]
    if (
        plan["plan_sha256"] != PLAN
        or plan["plan_sha256"] != digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        or frozen["route_freeze_sha256"] != ROUTES
        or frozen["route_freeze_sha256"] != digest({k: v for k, v in frozen.items() if k != "route_freeze_sha256"})
        or index["specification"] != specification()
    ):
        raise ValueError("foreign long9 frozen screen")
    refs = {r["uid"]: r for r in members["offline-scoring/references.json"]}
    jobs = {j["uid"]: j for j in plan["items"]}
    if len(jobs) != 9 or len(refs) != 9 or set(refs) != set(jobs):
        raise ValueError("incomplete original reference population")
    paired = []
    for uid, job in jobs.items():
        length = job["declared_window"]
        b = job["boundary"]
        ref = refs[uid]
        route = frozen["routes"][uid]
        if (
            ref["original_input_ids_sha256"] != b["input_ids_sha256"]
            or ref["task"] != job["source_task"]
            or route["original_input_ids_sha256"] != b["input_ids_sha256"]
        ):
            raise ValueError("references and model inputs differ")
        answers = {}
        for role, revision in [("mini", MINI_REVISION), ("small", SMALL_REVISION)]:
            prefix = f"standalone/{length}/{role}/measurements/"
            record = members[prefix + digest([uid, "answer", "standalone-" + role]) + ".json"]
            answers[role] = scored_answer(record, job, ref, role, expected_ids=b["input_ids"], revision=revision)
        prefix = f"profiles/{length}/measurements/"
        record = members[prefix + digest([uid, "answer", "routed"]) + ".json"]
        if record["route"]["route"] != route["route"]:
            raise ValueError("actual routed answer changed frozen dispatch")
        if route["route"] == "transfer":
            target = verify_mapped_answer(record, route, digest([frozen["donor_policy"], CHECKPOINT_SHA256]))
        else:
            if record["actual_donor_tokens"] != 0 or "capture" in record or record["terminal"]["load_receipts"]:
                raise ValueError("native fallback performed hidden transfer work")
            target = b["input_ids"]
        answers["routed"] = scored_answer(record, job, ref, "routed", expected_ids=target, revision=SMALL_REVISION)
        forced = members[prefix + digest([uid, "answer", "forced-bounded-diagnostic"]) + ".json"]
        if "reused_routed_record" in forced:
            if (
                route["route"] != "transfer"
                or forced["reused_routed_record"] != digest([uid, "answer", "routed"]) + ".json"
                or forced["new_model_requests"] != 0
            ):
                raise ValueError("invalid forced-diagnostic response reuse")
            answers["forced_bounded"] = dict(
                answers["routed"], arm="forced_bounded", response_reused=True, new_model_requests=0
            )
        else:
            if route["route"] != "native" or forced["qualifies_router_policy"] is not False:
                raise ValueError("forced diagnostic silently changed router")
            target = verify_mapped_answer(forced, route, digest([frozen["donor_policy"], CHECKPOINT_SHA256]))
            answers["forced_bounded"] = scored_answer(
                forced, job, ref, "forced_bounded", expected_ids=target, revision=SMALL_REVISION
            )
        delta = answers["routed"]["score"] - answers["small"]["score"]
        flags = []
        if delta:
            flags.append("routed_improves_native" if delta > 0 else "routed_loses_native")
        if answers["small"]["score"] == 1 and answers["routed"]["score"] < 1:
            flags.append("lost_native_full_credit")
        if any(a["cap_reached"] for a in answers.values()):
            flags.append("generation_cap_reached")
        if route["route"] == "native":
            flags.append("routed_native_fallback")
        paired.append(
            dict(
                uid=uid,
                source_task=job["source_task"],
                declared_window=length,
                original_input_ids_sha256=b["input_ids_sha256"],
                original_prompt_tokens=len(b["input_ids"]),
                question_messages=job["messages"],
                references=ref["references"],
                route=route,
                answers=answers,
                routed_minus_native=delta,
                flags=flags,
            )
        )
    by_length = {}
    for length in WINDOWS:
        rows = [r for r in paired if r["declared_window"] == length]
        if len(rows) != 3 or {r["source_task"] for r in rows} != set(TASKS):
            raise ValueError("incomplete declared length cell")
        by_length[str(length)] = dict(
            n=3,
            mean_score={
                a: sum(r["answers"][a]["score"] for r in rows) / 3
                for a in ("mini", "small", "routed", "forced_bounded")
            },
            mean_raw_reference_metric={
                a: sum(r["answers"][a]["reference_metric_score"] for r in rows) / 3
                for a in ("mini", "small", "routed", "forced_bounded")
            },
            genuine_transfer_n=sum(r["route"]["route"] == "transfer" for r in rows),
            lost_native_full_credit=sum(
                r["answers"]["small"]["score"] == 1 and r["answers"]["routed"]["score"] < 1 for r in rows
            ),
        )
    return dict(
        complete=True,
        n=9,
        by_length=by_length,
        plan_sha256=PLAN,
        route_freeze_sha256=ROUTES,
        synthetic_diagnostic=True,
        official_website_score_claim=False,
        confirmation_panel=False,
        full_answer_times_are_not_ttft=True,
        new_model_queries=0,
        uncertainty="One question per task and length; no meaningful within-cell confidence interval.",
    ), paired


def qualify_window(paired, length):
    rows = [r for r in paired if r["declared_window"] == length]
    if len(rows) != 3 or {r["source_task"] for r in rows} != set(TASKS):
        raise ValueError("qualification requires all three frozen task families")
    native_full = sum(r["answers"]["small"]["score"] == 1 for r in rows)
    lost = sum(r["answers"]["small"]["score"] == 1 and r["answers"]["routed"]["score"] < 1 for r in rows)
    gap = 100 * sum(r["answers"]["routed"]["score"] - r["answers"]["small"]["score"] for r in rows) / 3
    ties = sum(r["answers"]["routed"]["score"] == r["answers"]["small"]["score"] for r in rows)
    passed = native_full >= 1 and lost == 0 and gap >= -3
    return dict(
        qualified=passed,
        n=3,
        declared_window=length,
        native_full_credit_count=native_full,
        lost_native_full_credit=lost,
        native_full_credit_retained=(native_full - lost) / native_full if native_full else None,
        routed_minus_native_average_pp=gap,
        score_ties=ties,
        tie_explanation="Equal task scores; ties do not establish identical answers or population equivalence.",
        threshold=dict(
            minimum_native_full_credit_count=1, preserve_every_native_full_credit=True, minimum_average_gap_pp=-3
        ),
        sealed64_validates_long_window_generalization=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    while not (a.root / "verified.json").exists():
        save(a.output / "status.json", dict(stage="waiting_verified_complete_long9_evidence", new_model_queries=0))
        time.sleep(30)
    members, receipt, hashes = load_archive(a.root)
    summary, paired = score_members(members)
    save(a.output / "summary.json", summary)
    save(a.output / "source-receipt.json", receipt)
    save(
        a.output / "scorer-pins.json",
        dict(
            script_sha256=sha(Path(__file__)),
            ruler_module_sha256=sha(Path(__file__).parents[1] / "kvt/scoring/ruler.py"),
            input_manifest_sha256=hashes["offline-scoring/input-manifest.json"],
            reference_sidecar_sha256=hashes["offline-scoring/references.json"],
        ),
    )
    for name, rows in [("paired.jsonl", paired), ("interesting.jsonl", [r for r in paired if r["flags"]])]:
        with (a.output / name).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    prefix = R2 + "/long-context-quality-latency/long9-5ca0d76ef/quality"
    files = ["summary.json", "source-receipt.json", "scorer-pins.json", "paired.jsonl", "interesting.jsonl"]
    for name in files:
        publish_file(a.output / name, prefix + "/" + name)
    save(a.output / "verified.json", dict(readback_verified=True, files={name: sha(a.output / name) for name in files}))
    publish_file(a.output / "verified.json", prefix + "/verified.json")
    save(
        a.output / "status.json",
        dict(stage="complete", receipt=prefix + "/verified.json", receipt_sha256=sha(a.output / "verified.json")),
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
