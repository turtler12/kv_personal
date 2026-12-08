"""CPU-only posthoc structural routing screen; never invents hybrid timing."""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path
from statistics import median

from kvt_vllm import inkling_linked_anchors as v2
from kvt_vllm import inkling_linked_evidence as v1
from kvt_vllm.inkling_linked_dispatch import POLICY, dispatch
from kvt_vllm.inkling_selective_donor import lexical_evidence
from scripts.inkling_bounded_service import native_equivalent
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, sha
from scripts.inkling_lexical_route import POLICY as ROUTER
from scripts.inkling_lexical_route import route
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    Path(p).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def signatures(job):
    selected = job["selective"]
    return dict(
        original=job["selective"]["original_input_ids_sha256"],
        donor=digest(selected["donor_input_ids"]),
        receiver=digest(job["boundary"]["input_ids"]),
        control=digest(job["replay"]["compressed_input_ids"]),
        spans=digest(selected["small_native_evidence_spans"]),
        donor_spans=digest(selected["donor_original_spans"]),
        mapper=digest([selected["policy"], CHECKPOINT_SHA256]),
    )


def prepare(config):
    from tokenizers import Tokenizer

    out = Path(config["output"])
    out.mkdir(exist_ok=True)
    frozen = read(config["declaration"])
    for name, pin in frozen["source_sha256"].items():
        if sha(name) != pin:
            raise ValueError("frozen single rule/source changed: " + name)
    tok = Tokenizer.from_file(config["tokenizer"])
    tok.no_padding()
    tok.no_truncation()
    ledger = []
    jobs = {}
    for dataset, filename in config["inputs"].items():
        wrapper = read(filename)
        plan = wrapper.get("plan", wrapper)
        for original in plan["items"]:
            b = original["boundary"]
            ids = b["input_ids"]
            head = b["native_head_tokens"]
            end = original["prefix_length"]
            started = time.perf_counter()
            if end - head < ROUTER["min_context"]:
                decision = route([], [], head, end)
            else:
                evidence = lexical_evidence(ids, head, end, tok)
                decision = route(evidence["ranking"], evidence["ranges"], head, end)
            routing_ms = 1000 * (time.perf_counter() - started)
            row = dict(
                dataset=dataset,
                uid=original["uid"],
                original_input_ids_sha256=digest(ids),
                original_tokens=len(ids),
                route=decision,
                original_router_ms=routing_ms,
                plan_sha256=plan["plan_sha256"],
                variant=None,
                service_dispatch_cpu_ms=routing_ms,
            )
            if end - head >= ROUTER["min_context"]:
                started = time.perf_counter()
                choice = dispatch(ids, head, end, tok)
                structural_ms = 1000 * (time.perf_counter() - started)
                selector = v2 if choice["variant"] == "v2" else v1
                started = time.perf_counter()
                job = selector.select(original, tok)
                selection_ms = 1000 * (time.perf_counter() - started)
                row.update(
                    variant=choice["variant"],
                    structural=choice,
                    structural_dispatch_ms=structural_ms,
                    chosen_selector_ms=selection_ms,
                    selected_signatures=signatures(job),
                    diagnostic_forced_branch_only=decision["route"] != "transfer",
                )
                if decision["route"] == "transfer":
                    row["service_dispatch_cpu_ms"] += structural_ms + selection_ms
                jobs[digest([dataset, original["uid"]])] = job
            ledger.append(row)
    save(out / "selected-jobs.json", jobs)
    save(
        out / "input-ledger.json",
        dict(
            declaration_sha256=sha(config["declaration"]),
            policy=POLICY,
            inputs_sha256={k: sha(v) for k, v in config["inputs"].items()},
            tokenizer_sha256=sha(config["tokenizer"]),
            host=platform.platform(),
            processor=platform.processor(),
            timing_scope="one sequential local CPU pass, tokenizer already loaded; no model or mapping time",
            selected_jobs_sha256=sha(out / "selected-jobs.json"),
            rows=ledger,
            model_calls=0,
            sealed_access=False,
            variant_counts=dict(Counter((r["variant"] or "short_native") for r in ledger)),
        ),
    )


def exact_answer(job, mapped, control, *, compact=False):
    expected = signatures(job)
    if compact:
        attempt = mapped["raw_request"]
        ctrl = control["raw_request"]
        selected = attempt["selective"]
        actual_ids = attempt["actual_target_input_ids"]
        control_ids = ctrl["actual_target_input_ids"]
        translation = attempt["translation"]
        original = attempt["original_input_ids_sha256"]
        loads = attempt["terminal"]["load_receipts"]
        qkv = attempt["capture"]["actual_qkv_proofs"]
        if (
            attempt["status"] != "ok"
            or sorted(r["rank"] for r in loads) != list(range(8))
            or not all(r["prefill_complete"] for r in loads)
            or not qkv
            or any(r["input_ids_sha256"] != digest(selected["donor_input_ids"]) for r in qkv)
        ):
            raise ValueError("historical source or receiver execution proof missing")
    else:
        attempt = mapped["runtime_attempt"]
        entry = attempt["mapping_receipt"]
        selected = entry["translation"]["selective"]
        actual_ids = attempt["actual_input_ids"]
        control_ids = control["actual_input_ids"]
        translation = entry["translation"]
        original = attempt["original_input_ids_sha256"]
        if entry["donor_capture"]["input_ids"] != selected["donor_input_ids"]:
            raise ValueError("actual donor capture differs")
        if sorted(r["rank"] for r in attempt["load_receipts"]) != list(range(8)):
            raise ValueError("not eight actual receiver loads")
        if attempt["generation"] != job["generation"] or control["generation"] != job["generation"]:
            raise ValueError("generation differs")
    observed = dict(
        original=original,
        donor=digest(selected["donor_input_ids"]),
        receiver=digest(actual_ids),
        control=digest(control_ids),
        spans=digest(selected["small_native_evidence_spans"]),
        donor_spans=digest(selected["donor_original_spans"]),
        mapper=translation["mapper_sha256"],
    )
    if observed != expected:
        raise ValueError("selected inputs/mapper differ from executed arm: " + job["uid"])
    return observed


def score_development(config):
    out = Path(config["output"])
    ledger = read(out / "input-ledger.json")
    jobs = read(out / "selected-jobs.json")
    native = read(config["inputs"]["development64"])
    for variant, pin in {
        "v1": "5617c57fe95eb373c86e426022baea9a9c96e20ab1215040d48a2a7361b8c8ba",
        "v2": "19d67cea5b2c1995bb2b0a245274aa14d59bb48adf92544022a0dda687b74a92",
    }.items():
        receipt_path = Path(config["development_pairs"][variant]).parent / "verified.json"
        receipt = read(receipt_path)
        if sha(receipt_path) != pin or not receipt["readback_verified"]:
            raise ValueError("unverified historical official service")
        for key in ("development_pairs", "development_service_pairs"):
            path = Path(config[key][variant])
            if receipt["files"][path.name] != sha(path):
                raise ValueError("historical paired bytes differ")
    sources = {v: {r["uid"]: r for r in rows(p)} for v, p in config["development_pairs"].items()}
    services = {v: {r["uid"]: r for r in rows(p)} for v, p in config["development_service_pairs"].items()}
    pairs = []
    genuine = []
    for row in [r for r in ledger["rows"] if r["dataset"] == "development64"]:
        uid = row["uid"]
        if row["variant"] is not None:
            for arm in ("small", "big"):
                if not native_equivalent(sources["v1"][uid]["answers"][arm], sources["v2"][uid]["answers"][arm]):
                    raise ValueError("native references differ across variants")
            selected = sources[row["variant"]][uid]
            a = selected["answers"]
            exact = exact_answer(jobs[digest(["development64", uid])], a["mapped"], a["evidence_only"])
            genuine.append(
                dict(
                    uid=uid,
                    variant=row["variant"],
                    exact_signatures=exact,
                    native_score=a["big"]["score"],
                    selected_score=a["mapped"]["score"],
                    control_score=a["evidence_only"]["score"],
                    v1_score=sources["v1"][uid]["answers"]["mapped"]["score"],
                    v2_score=sources["v2"][uid]["answers"]["mapped"]["score"],
                )
            )
        base = services["v1"][uid]
        actual_route = dict(
            row["route"], input_tokens=row["original_tokens"], original_sha256=row["original_input_ids_sha256"]
        )
        for frozen_route in (base["route"], services["v2"][uid]["route"]):
            if set(actual_route) != set(frozen_route) or any(
                not math.isclose(v, frozen_route[k], rel_tol=0, abs_tol=1e-12)
                if isinstance(v, float)
                else v != frozen_route[k]
                for k, v in actual_route.items()
            ):
                raise ValueError("original service router differs")
        answers = copy.deepcopy(base["answers"])
        if row["route"]["route"] == "transfer":
            answers["mapped"] = copy.deepcopy(sources[row["variant"]][uid]["answers"]["mapped"])
        else:
            answers["mapped"] = dict(answers["big"], arm="mapped")
        pairs.append(
            dict(
                uid=uid,
                question=base["question"],
                gold=base["gold"],
                answers=answers,
                selected_variant=row["variant"] if row["route"]["route"] == "transfer" else "native_fallback",
                original_route=row["route"],
            )
        )
    quality = summarize(
        native["quality"]["manifest"], [r["answers"][a] for r in pairs for a in ["small", "big", "mapped"]]
    )
    report = dict(
        posthoc=True,
        policy=POLICY,
        declaration_sha256=sha(config["declaration"]),
        n=64,
        genuine_n=len(genuine),
        quality=quality,
        transfer_variants=dict(Counter(r["selected_variant"] for r in pairs)),
        genuine_mean_score=sum(r["selected_score"] for r in genuine) / len(genuine),
        genuine_native_mean_score=sum(r["native_score"] for r in genuine) / len(genuine),
        genuine_matched_control_mean_score=sum(r["control_score"] for r in genuine) / len(genuine),
        genuine_native_full_retention=sum(r["native_score"] == r["selected_score"] == 1 for r in genuine)
        / sum(r["native_score"] == 1 for r in genuine),
        prospective_genuine16_eligible=(
            sum(r["native_score"] == r["selected_score"] == 1 for r in genuine)
            / sum(r["native_score"] == 1 for r in genuine)
            >= 0.95
            and 100 * sum(r["selected_score"] - r["native_score"] for r in genuine) / len(genuine) >= -3
        ),
        prospective_rule=dict(minimum_native_full_retention=0.95, maximum_macro_gap_pp=3),
        genuine_native_full=sum(r["native_score"] == 1 for r in genuine),
        genuine_native_full_retained=sum(r["native_score"] == r["selected_score"] == 1 for r in genuine),
        genuine_losses=[r for r in genuine if r["native_score"] == 1 and r["selected_score"] < 1],
        per_variant_changes=genuine,
        input_ledger_sha256=sha(out / "input-ledger.json"),
        paired_source_sha256={k: sha(v) for k, v in config["development_pairs"].items()},
        historical_clocks_not_combined=True,
        model_requests=0,
        holdout_used=False,
        service_cpu_dispatch_ms_median=median(
            r["service_dispatch_cpu_ms"] for r in ledger["rows"] if r["dataset"] == "development64"
        ),
    )
    save(out / "development-summary.json", report)
    (out / "development-paired.jsonl").write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in pairs))


def score_long(config):
    out = Path(config["output"])
    ledger = read(out / "input-ledger.json")
    jobs = read(out / "selected-jobs.json")
    sources = {}
    source_hashes = {}
    for dataset, variants in config["long_pairs"].items():
        sources[dataset] = {}
        for variant, paths in variants.items():
            sources[dataset][variant] = {}
            for name in paths:
                path = Path(name)
                source_hashes[str(path)] = sha(path)
                for row in rows(path):
                    if row["uid"] in sources[dataset][variant]:
                        raise ValueError("duplicate historical original")
                    sources[dataset][variant][row["uid"]] = row
    joined = []
    for row in ledger["rows"]:
        if row["dataset"] == "development64":
            continue
        chosen = sources.get(row["dataset"], {}).get(row["variant"], {}).get(row["uid"])
        report = dict(
            uid=row["uid"],
            dataset=row["dataset"],
            variant=row["variant"],
            route=row["route"],
            original_input_ids_sha256=row["original_input_ids_sha256"],
            original_tokens=row["original_tokens"],
            structural_dispatch_ms=row["structural_dispatch_ms"],
            service_dispatch_cpu_ms=row["service_dispatch_cpu_ms"],
        )
        if chosen is None:
            report.update(status="unexecuted_selected_arm", selected_answer_score=None)
        else:
            answers = chosen["answers"]
            m, c, n = (
                ("linked_mapped", "linked_evidence_only", "small")
                if "linked_mapped" in answers
                else ("mapped", "evidence_only", "native_small")
            )
            try:
                exact = exact_answer(jobs[digest([row["dataset"], row["uid"]])], answers[m], answers[c], compact=True)
            except ValueError as error:
                report.update(status="executed_input_mismatch", selected_answer_score=None, error=str(error))
            else:
                report.update(
                    status="exact_historical_execution",
                    exact_signatures=exact,
                    selected_answer_score=answers[m]["score"],
                    native_small_score=answers[n]["score"],
                    matched_control_score=answers[c]["score"],
                    selected_cap_reached=answers[m]["cap_reached"],
                    answers={k: answers[k] for k in (m, c, n)},
                )
                report["historical_clocks_not_hybrid_measurements"] = dict(
                    stock_ms=chosen.get("stock_client_ttft_ms"),
                    selected_implementation_ms=chosen["timing"].get("client_ttft_ms"),
                )
        joined.append(report)
    save(
        out / "long-natural-joined.json",
        dict(
            posthoc=True,
            rows=joined,
            source_files_sha256=source_hashes,
            exact_original_and_selected_ids_required=True,
            missing_not_imputed=True,
            no_new_model_requests=True,
            no_hybrid_speedup_claim=True,
            natural_service_transfer_coverage=0,
            natural_service_n=6,
            natural_forced_diagnostic_never_counted_as_service_transfer=True,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "development", "long"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    {"prepare": prepare, "development": score_development, "long": score_long}[a.mode](read(a.config))


if __name__ == "__main__":
    main()
