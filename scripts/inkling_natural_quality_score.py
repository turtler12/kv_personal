"""Offline official letter scoring for the frozen natural6 diagnostic, never a release gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from kvt.evals.benches.extract import letter_extractor
from kvt.scoring.letter import outcome
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, MINI_REVISION, SMALL_REVISION, sha
from scripts.inkling_confirmation_run import IMAGE, R2, publish_file, save
from scripts.inkling_long_quality_score import load_archive, verify_mapped_answer
from scripts.inkling_quality import digest

PLAN = "cee328332bc32351b3d693fd2bf0a0aa4e2417e0f9781755fab6e70e6906c03f"
ROUTES = "4b9ccb2de9bb9602ecec497bf724103e0fcc76454afcca9317548a5d0e9e3501"
MAPPER = "9da751e5f0c28456a0164254711c6930ee7ba14f0ca2efbb9f802ee79aaedc53"
WINDOWS = (65536, 131072, 262144)
ARMS = ("mini", "small", "routed", "forced_bounded", "eager_small_auxiliary")
PREFIX = R2 + "/long-context-quality-latency/natural-longbench6-f5012fa29/quality"


def score_answer(record, job, ref, arm, expected_ids, revision, stock_deployment=None, *, generation_cap=128):
    terminal = record["terminal"]
    response, tokens = terminal["response"], terminal["token_ids"]
    if (
        job["generation"] != dict(max_tokens=generation_cap, temperature=0, seed=42)
        or record["uid"] != job["uid"]
        or record["status"] != "ok"
        or record["client_ttft_ms"] is not None
        or terminal["actual_input_ids"] != expected_ids
        or response["input_ids_sha256"] != digest(expected_ids)
        or response["raw_output_ids"] != tokens
        or response["gen_tokens"] != len(tokens)
        or not 0 < len(tokens) <= generation_cap
        or response["finish"] not in ("stop", "length")
    ):
        raise ValueError("answer lacks exact input/raw-output/finish proof")
    if stock_deployment is None:
        if (
            terminal["client_ttft_ms"] is not None
            or terminal["identity"]["model_revision"] != revision
            or terminal["actual_input_ids_sha256"] != digest(expected_ids)
        ):
            raise ValueError("eager answer model identity changed")
    else:
        argv = stock_deployment["command"]
        choices = [c for f in record["frames"] for c in f.get("choices", [])]
        streamed = [t for c in choices for t in (c.get("token_ids") or [])]
        finishes = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        if (
            stock_deployment["revision"] != revision
            or revision != SMALL_REVISION
            or stock_deployment["image"] != IMAGE
            or "--enforce-eager" in argv
            or "--no-enable-prefix-caching" not in argv
            or any(argv[argv.index(k) + 1] != v for k, v in (("--tensor-parallel-size", "8"), ("--max-num-seqs", "1")))
            or not stock_deployment["download_metadata"]
            or any(v.splitlines()[0] != revision for v in stock_deployment["download_metadata"].values())
            or record["revision"] != revision
            or record["deployment_sha256"] != digest(stock_deployment)
            or record["generation"] != job["generation"]
            or record["actual_input_ids"] != expected_ids
            or record["input_ids_sha256"] != digest(expected_ids)
            or record["original_input_ids_sha256"] != digest(expected_ids)
            or streamed != tokens
            or record["token_ids"] != tokens
            or finishes != [record["finish_reason"]]
            or response["finish"] != record["finish_reason"]
            or record["usage"]["prompt_tokens"] != len(expected_ids)
            or record["usage"]["completion_tokens"] != len(tokens)
            or not record["cpu_only_parsing"]
            or record["official_parser"] != "installed pinned vLLM Inkling ReasoningParserManager"
        ):
            raise ValueError("stock answer lacks compiled deployment/stream proof")
    if ref["scorer"] != "letter" or not ref["spec"]["prompt"]["boxed_fallback"]:
        raise ValueError("foreign frozen scorer specification")
    prediction = letter_extractor(ref["spec"]["prompt"]["answer_pattern"])(response["text"])
    result = outcome(
        SimpleNamespace(finish=response["finish"], looped=response.get("looped", False)),
        prediction if response["finish"] == "stop" else None,
        ref["gold"],
    )
    return dict(
        arm=arm,
        answer=response["text"],
        reasoning=response.get("reasoning"),
        prediction=prediction,
        score=float(result == "correct"),
        outcome=result,
        finish=response["finish"],
        cap_reached=response["finish"] == "length",
        generation_cap=generation_cap,
        original_benchmark_generation_cap=ref["spec"]["budget_first"],
        raw_output_ids=tokens,
        raw_output_text=response["raw_output_text"],
        raw_request=record,
        scorer="repository letter extractor + letter.outcome; only stopped non-looped correct answers score1",
    )


def summarize(paired, not_evaluated):
    by_length = {}
    for length in WINDOWS:
        rows = [r for r in paired if r["declared_window"] == length]
        if len(rows) not in (0, 2):
            raise ValueError("partial natural window cannot be reported complete")
        by_length[str(length)] = dict(
            evaluated_n=len(rows),
            frozen_n=2,
            mean_score={a: sum(r["answers"][a]["score"] for r in rows) / len(rows) if rows else None for a in ARMS},
            service_transfer_n=0,
            forced_diagnostic_n=len(rows),
            native_full_credit=sum(r["answers"]["small"]["score"] == 1 for r in rows),
            forced_lost_native_full_credit=sum(
                r["answers"]["small"]["score"] == 1 and r["answers"]["forced_bounded"]["score"] < 1 for r in rows
            ),
        )
    return dict(
        complete=True,
        frozen_n=6,
        evaluated_n=len(paired),
        by_length=by_length,
        not_evaluated=not_evaluated,
        plan_sha256=PLAN,
        route_freeze_sha256=ROUTES,
        service_transfer_n=0,
        forced_transfer_is_service=False,
        primary_native_small="stock compiled Small full answer",
        eager_small_is_auxiliary=True,
        uniform_generation_cap=128,
        official_website_full_budget_claim=False,
        confirmation_release_authority=False,
        new_model_queries=0,
        uncertainty="Two predeclared documents per eligible window; no population-equivalence claim.",
    )


def score_members(members, hashes):
    manifest = members["offline-scoring/input-manifest.json"]
    for name, expected in manifest["files"].items():
        if Path(name).name != name or hashes["offline-scoring/" + name] != expected:
            raise ValueError("frozen natural input bytes changed")
    bundle = members["runtime-only.json"]
    plan, frozen = bundle["plan"], bundle["routes"]
    if (
        plan != members["offline-scoring/runtime-plan.json"]
        or frozen != members["offline-scoring/routes.json"]
        or plan["plan_sha256"] != PLAN
        or hashlib.sha256(
            json.dumps(
                {k: v for k, v in plan.items() if k != "plan_sha256"}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        != PLAN
        or frozen["route_freeze_sha256"] != ROUTES
        or digest({k: v for k, v in frozen.items() if k != "route_freeze_sha256"}) != ROUTES
        or frozen["checkpoint_sha256"] != CHECKPOINT_SHA256
    ):
        raise ValueError("foreign natural panel or route freeze")
    jobs = {j["uid"]: j for j in plan["items"]}
    refs = {r["uid"]: r for r in members["offline-scoring/references.json"]}
    gates = members["length-gates.json"]
    if len(jobs) != 6 or set(refs) != set(jobs) or set(gates) != {str(w) for w in WINDOWS}:
        raise ValueError("incomplete frozen population or window decisions")
    paired, skipped = [], []
    for uid, job in jobs.items():
        length, b, ref = job["declared_window"], job["boundary"], refs[uid]
        route, gate = frozen["routes"][uid], gates[str(length)]
        if (
            route["route"] != "native"
            or ref["original_input_ids_sha256"] != b["input_ids_sha256"]
            or digest(b["input_ids"]) != b["input_ids_sha256"]
            or job["generation"] != dict(temperature=0, seed=42, max_tokens=128)
            or gate["declared_window"] != length
            or type(gate["qualified"]) is not bool
            or gate["qualified"] != gate["record"]["qualified"]
            or gate["record"]["declared_window"] != length
        ):
            raise ValueError("changed natural dispatch, inputs, budget or length gate")
        if not gate["qualified"]:
            if any(k.startswith((f"profiles/{length}/measurements/", f"standalone/{length}/")) for k in members):
                raise ValueError("unqualified natural window contains model results")
            skipped.append(dict(uid=uid, declared_window=length, reason="RULER window did not qualify"))
            continue
        answers = {}
        for role, arm, revision in (
            ("mini", "mini", MINI_REVISION),
            ("small", "eager_small_auxiliary", SMALL_REVISION),
        ):
            record = members[
                f"standalone/{length}/{role}/measurements/" + digest([uid, "answer", "standalone-" + role]) + ".json"
            ]
            answers[arm] = score_answer(record, job, ref, arm, b["input_ids"], revision)
        stock_prefix = f"stock-small/{length}/"
        stock = members[stock_prefix + "answers/" + digest(uid) + ".json"]
        answers["small"] = score_answer(
            stock, job, ref, "small", b["input_ids"], SMALL_REVISION, members[stock_prefix + "deployment.json"]
        )
        prefix = f"profiles/{length}/measurements/"
        routed = members[prefix + digest([uid, "answer", "routed"]) + ".json"]
        if (
            routed["route"]["route"] != "native"
            or routed["actual_donor_tokens"] != 0
            or "capture" in routed
            or routed["terminal"]["load_receipts"]
        ):
            raise ValueError("native fallback performed hidden transfer work")
        answers["routed"] = score_answer(routed, job, ref, "routed", b["input_ids"], SMALL_REVISION)
        forced = members[prefix + digest([uid, "answer", "forced-bounded-diagnostic"]) + ".json"]
        if forced["qualifies_router_policy"] is not False or "reused_routed_record" in forced:
            raise ValueError("forced natural transfer was substituted for service")
        target = verify_mapped_answer(forced, route, MAPPER)
        answers["forced_bounded"] = score_answer(forced, job, ref, "forced_bounded", target, SMALL_REVISION)
        flags = ["routed_native_fallback", "forced_transfer_separate_diagnostic"]
        for arm in ("routed", "forced_bounded", "eager_small_auxiliary"):
            delta = answers[arm]["score"] - answers["small"]["score"]
            if delta:
                flags.append(arm + ("_wins_stock_native" if delta > 0 else "_loses_stock_native"))
        if any(a["cap_reached"] for a in answers.values()):
            flags.append("generation_cap_reached")
        paired.append(
            dict(
                uid=uid,
                declared_window=length,
                original_prompt_tokens=len(b["input_ids"]),
                original_input_ids_sha256=b["input_ids_sha256"],
                question=ref["question"],
                options=ref["options"],
                gold=ref["gold"],
                route=route,
                answers=answers,
                flags=flags,
            )
        )
    return summarize(paired, skipped), paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    while not (a.root / "verified.json").exists():
        save(a.output / "status.json", dict(stage="waiting_verified_natural_evidence", new_model_queries=0))
        time.sleep(30)
    members, receipt, hashes = load_archive(a.root)
    summary, paired = score_members(members, hashes)
    save(a.output / "summary.json", summary)
    save(a.output / "source-receipt.json", receipt)
    save(
        a.output / "scorer-pins.json",
        dict(
            script_sha256=sha(Path(__file__)),
            extractor_sha256=sha(Path(__file__).parents[1] / "kvt/evals/benches/extract.py"),
            scorer_sha256=sha(Path(__file__).parents[1] / "kvt/scoring/letter.py"),
            input_manifest_sha256=hashes["offline-scoring/input-manifest.json"],
        ),
    )
    for name, rows in (("paired.jsonl", paired), ("interesting.jsonl", [r for r in paired if r["flags"]])):
        with (a.output / name).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    files = ["summary.json", "source-receipt.json", "scorer-pins.json", "paired.jsonl", "interesting.jsonl"]
    for name in files:
        publish_file(a.output / name, PREFIX + "/" + name)
    save(a.output / "verified.json", dict(readback_verified=True, files={n: sha(a.output / n) for n in files}))
    publish_file(a.output / "verified.json", PREFIX + "/verified.json")
    save(
        a.output / "status.json",
        dict(stage="complete", receipt=PREFIX + "/verified.json", receipt_sha256=sha(a.output / "verified.json")),
    )


if __name__ == "__main__":
    main()
