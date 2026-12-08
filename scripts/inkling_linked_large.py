"""One frozen8192 evidence ablation on the same six natural documents; private publication."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import shutil
import time
from pathlib import Path

from scripts import inkling_linked_natural as original
from scripts import inkling_natural_coverage as coverage
from scripts import inkling_natural_coverage_score as scoring
from scripts.inkling_confirmation_length import verify_stock
from scripts.inkling_confirmation_release import verify_deployment
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_screen import CHECKPOINT, digest, receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_selective_timing_runner import run_profile

SCOPE = "natural-linked-8192-six-diagnostic-v1"
WINDOWS = (65536, 131072, 262144)
MODULE = "kvt_vllm.inkling_linked_large_runtime"


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_linked_large_evidence import POLICY, select

    root = Path(config["output"])
    frozen = Path(config["frozen_inputs"])
    baseline, prior = original.prepare(frozen, Path(config["models"]) / "Mini/tokenizer.json", windows=WINDOWS)
    tok = Tokenizer.from_file(str(Path(config["models"]) / "Mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    freeze = {}
    geometry = {}
    for job in baseline["natural"]["plan"]["items"]:
        actual = select(job, tok)
        ids = actual["boundary"]["input_ids"]
        control = actual["replay"]["compressed_input_ids"]
        s = actual["selective"]
        m = actual["memory"]
        assert len(s["donor_input_ids"]) <= 1024 and len(m["bins"]) == 32 and m["native_evidence_tokens"] <= 8192
        required = max(len(ids), len(control)) + job["generation"]["max_tokens"]
        assert required <= 16384 and job["generation"] == dict(max_tokens=128, temperature=0, seed=42)
        freeze[job["uid"]] = dict(
            donor=digest(s["donor_input_ids"]),
            receiver=digest(ids),
            control=digest(control),
            spans=m["native_evidence_spans"],
        )
        geometry[job["uid"]] = dict(
            window=job["declared_window"],
            original_tokens=len(job["boundary"]["input_ids"]),
            donor_tokens=len(s["donor_input_ids"]),
            translated_slots=32,
            native_head_tokens=actual["boundary"]["native_head_tokens"],
            evidence_tokens=m["native_evidence_tokens"],
            separator_tokens=len(ids)
            - actual["boundary"]["native_head_tokens"]
            - 32
            - m["native_evidence_tokens"]
            - (len(job["boundary"]["input_ids"]) - job["prefix_length"]),
            question_tokens=len(job["boundary"]["input_ids"]) - job["prefix_length"],
            receiver_tokens=len(ids),
            control_tokens=len(control),
            generation_cap=128,
            required_capacity=required,
            configured_capacity=16384,
            source_spans=s["donor_original_spans"],
            native_evidence_spans=m["native_evidence_spans"],
            dropped_by_both=s["dropped_by_both_models"],
        )
    bundle = dict(natural=baseline["natural"], freeze=freeze, windows=list(WINDOWS), policy=POLICY)
    declaration = dict(
        prior,
        format=SCOPE,
        policy=POLICY,
        base_selector_sha256=prior["selector_sha256"],
        selector_sha256=sha(Path(select.__code__.co_filename)),
        mapper_sha256=digest([POLICY, CHECKPOINT]),
        runtime_sha256=digest(bundle),
        eligible_intervention_windows=list(WINDOWS),
        qualification=None,
        promotion_gates_waived_for_diagnostic_only=True,
        only_selection_change="linked-v1 evidence ceiling3072→8192",
        new_unique_uids=0,
        new_answers=12,
        new_candidate_timing_requests=4,
        native_answers_reused=True,
        matched_passage_controls=True,
        receiver_max_model_len=16384,
        conditional_fresh_validation=dict(
            all_six_average_gap_min=-0.03,
            native_full_credit_retention_min=0.95,
            native_full_credit_min=1,
            requires_same_length_stock_speedup_min=1.5,
            selector_and_budgets_must_remain_frozen=True,
        ),
        confirmation_release_authority=False,
    )
    original.stage_offline(frozen, root)
    for name, value in [
        ("runtime-only.json", bundle),
        ("predeclaration.json", declaration),
        ("geometry.json", geometry),
        (
            "quality-gate.json",
            dict(
                scope=SCOPE,
                declaration_sha256=digest(declaration),
                runtime_sha256=digest(bundle),
                posthoc_same_six=True,
                confirmation_release_authority=False,
            ),
        ),
    ]:
        p = root / name
        if p.exists() and read(p) != value:
            raise ValueError("immutable larger-evidence freeze changed")
        if not p.exists():
            save(p, value)
    return declaration


def complete_priority(path):
    if not path.exists():
        return False
    value = read(path)
    return value.get("stage") in {
        "complete",
        "failed",
        "rejected",
        "rejected_complete_development",
        "rejected_training",
        "complete_model_archive",
        "not_promoted",
        "not_promoted_no_qa",
        "training_rejected",
        "excluded_gate_failed",
        "negative_stop",
        "not_triggered",
        "model_complete",
    }


def timing(root, window, bundle, config):
    directory = root / "profiles" / str(window) / "measurements"
    deployment = read(directory / "deployment.json")
    stock = root / str(window) / "timing-stock"
    members = {}
    for p in stock.rglob("*"):
        if p.is_file() and p.suffix == ".json":
            members[f"stock-small/{window}/" + str(p.relative_to(stock))] = read(p)
        elif p.is_file() and p.name.endswith(".metrics.gz"):
            members[f"stock-small/{window}/" + str(p.relative_to(stock))] = p.read_bytes()
    jobs = {j["uid"]: j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == window}
    clocks, stock_deployment = verify_stock(
        members,
        jobs,
        bundle["natural"]["plan"]["plan_sha256"],
        window,
        deployment["small"]["hostname"],
        expected_count=2,
    )
    mapper = digest([bundle["policy"], CHECKPOINT])
    identity = verify_deployment(dict(deployment, batch_size=1), dict(donor_policy=bundle["policy"]), mini_world=4)
    rows = []
    for uid, job in jobs.items():
        record = read(directory / (digest([uid, "timing"]) + ".json"))
        frozen = bundle["freeze"][uid]
        assert (
            record["uid"] == uid
            and record["deployment_sha256"] == identity
            and record["original_input_ids_sha256"] == job["boundary"]["input_ids_sha256"]
        )
        assert (
            record["policy"] == bundle["policy"]
            and record["forced_intervention"]
            and not record["qualifies_router_policy"]
        )
        verify_mapped_answer(
            receiver_proof_view(record, deployment, timing=True),
            dict(
                bounded_donor_ids_sha256=frozen["donor"],
                bounded_donor_tokens=1024,
                forced_receiver_ids_sha256=frozen["receiver"],
                forced_native_evidence_spans=frozen["spans"],
            ),
            mapper,
        )
        elapsed = record["client_ttft_ms"]
        assert (
            math.isfinite(elapsed)
            and elapsed > 0
            and len(record["token_ids"]) == 1
            and record["terminal"]["token_ids"] == record["token_ids"]
            and not record["native_head_amortized"]
        )
        rows.append(
            dict(
                uid=uid,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                actual_original_tokens=len(job["boundary"]["input_ids"]),
                stock_client_ttft_ms=clocks[uid],
                genuine_client_ttft_ms=elapsed,
                stock_over_genuine=clocks[uid] / elapsed,
                actual_source_tokens=record["capture"]["source_prompt_tokens"],
                cold_record_sha256=sha(directory / (digest([uid, "timing"]) + ".json")),
            )
        )
    return dict(
        n=2,
        rows=rows,
        stock_total_ms=sum(r["stock_client_ttft_ms"] for r in rows),
        genuine_total_ms=sum(r["genuine_client_ttft_ms"] for r in rows),
        stock_over_genuine_total=sum(r["stock_client_ttft_ms"] for r in rows)
        / sum(r["genuine_client_ttft_ms"] for r in rows),
        comparison="exact original IDs and same host; compiled standalone SmallTP8 vs separately measured co-resident MiniTP4/SmallTP8 genuine forced intervention",
        stock_hostname=stock_deployment["hostname"],
        original_router_overhead_included=False,
        confirmation_release_authority=False,
    )


def run(config):
    root = Path(config["output"])
    prior = Path(config["coverage_root"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != pin:
                raise ValueError("larger-evidence source changed: " + name)
        bundle = read(root / "runtime-only.json")
        decl = read(root / "predeclaration.json")
        assert digest(bundle) == decl["runtime_sha256"] and digest(decl) == config["declaration_sha256"]
        for name in ("runtime-only.json", "predeclaration.json", "geometry.json", "quality-gate.json", "config.json"):
            publish_file(root / name, config["archive"] + "/freeze/" + name)
        save(root / "status.json", dict(stage="waiting_priority_quality", new_model_queries=0))
        while not (
            (prior / "quality-six/verified.json").exists()
            and all(complete_priority(Path(p)) for p in config["priority_status"])
        ):
            time.sleep(30)
        assert read(prior / "quality-six/verified.json")["readback_verified"]
        rows = []
        timings = []
        for window in WINDOWS:
            folder = root / str(window)
            folder.mkdir(exist_ok=True)
            jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == window]
            source = prior / str(window)
            references = {}
            for role, record in read(source / "reference-reuse.json").items():
                src = source / "references" / role
                for name, pin in record["files"].items():
                    assert sha(src / name) == pin
                references[role] = dict(
                    original_path=str(src), files=original.snapshot(src, folder / "references" / role)
                )
            save(folder / "reference-reuse.json", references)
            if window > 65536:
                stock_source = Path(config["original_natural_root"]) / "stock-small" / str(window)
                summary = read(stock_source / "summary.json") if (stock_source / "summary.json").exists() else {}
                if summary.get("n") != 2 or len(summary.get("rows", [])) != 2:
                    stock_source = root / "stock-small" / str(window)
                    stock_cfg = dict(
                        config,
                        stock_case_count=2,
                        stock_full_answers=False,
                        stock_timing=True,
                        stock_container_prefix="inkling-large-evidence-stock",
                    )
                    save(root / "status.json", dict(stage="queued_native_timing", window=window))
                    with original.common.acquire(config, root):
                        original.stock(stock_cfg, dict(length=window), root, bundle["natural"])
                save(
                    folder / "stock-reuse.json",
                    dict(source=str(stock_source), files=original.snapshot(stock_source, folder / "timing-stock")),
                )
            count = 4 if window == 65536 else 6
            donor = 2 if window == 65536 else 4
            cfg = dict(
                config,
                inputs=str(root / "runtime-only.json"),
                backend_module=MODULE,
                separate_profile_stores=True,
                panel_intent=dict(
                    planned_prompt_ids=[j["uid"] for j in jobs],
                    planned_native_controls=2,
                    planned_selective_requests=donor,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=donor,
                    bounded_donor_forwards=donor,
                    planned_candidate_arm="forced-linked-8192",
                    max_donor_tokens=1024,
                    planned_total_requests=count,
                    planned_timing_requests=count - 4,
                    planned_mapped_answers=2,
                    planned_evidence_only_answers=2,
                    confirmation_release_authority=False,
                ),
            )
            save(root / "status.json", dict(stage="queued_candidate", window=window))
            with original.common.acquire(config, root):
                run_profile(
                    cfg,
                    dict(
                        length=window, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=16384
                    ),
                    root,
                )
            assert read(root / "profiles" / str(window) / "outcome.json")["status"] == "complete"
            directory = root / "profiles" / str(window) / "measurements"
            ledger = {}
            for job in jobs:
                for arm in ("mapped", "evidence_only"):
                    record = coverage.existing_answer(
                        directory, job, arm, dict(bundle["freeze"][job["uid"]], policy=bundle["policy"])
                    )
                    assert record
                    key = digest([job["uid"], arm])
                    target = folder / "answers" / key
                    target.mkdir(parents=True, exist_ok=True)
                    for field, name in [("path", "record.json"), ("deployment", "deployment.json")]:
                        destination = target / name
                        if destination.exists():
                            assert sha(destination) == sha(Path(record[field])), (
                                "saved answer changed during CPU resume"
                            )
                        else:
                            shutil.copy2(record[field], destination)
                        record[field] = str(target / name)
                    ledger[key] = dict(record, uid=job["uid"], arm=arm, reused=False)
            save(folder / "answer-ledger.json", ledger)
            save(
                folder / "model-complete.json",
                dict(
                    complete=True,
                    n=2,
                    answers=4,
                    new_candidate_answers=4,
                    reused_candidate_answers=0,
                    service_transfer_n=0,
                ),
            )
            paired, result = scoring.score_window(root, window, scope=SCOPE, mapper=decl["mapper_sha256"])
            result.update(new_timing_requests=count - 4, policy=bundle["policy"], posthoc_same_six=True)
            if window > 65536:
                comparison = timing(root, window, bundle, config)
                save(folder / "timing-comparison.json", comparison)
                timings.append(comparison)
            receipt = folder / "quality/verified.json"
            if receipt.exists():
                verified = read(receipt)
                assert verified["readback_verified"]
                for name, pin in verified["files"].items():
                    assert sha(folder / "quality" / name) == pin, "published window changed"
                assert read(folder / "quality/summary.json") == result
                assert [
                    json.loads(line) for line in (folder / "quality/paired.jsonl").read_text().splitlines()
                ] == paired
            else:
                scoring.publish(
                    root, folder / "quality", paired, result, config["archive"] + "/" + str(window) + "/quality"
                )
            rows.extend(paired)
        result = scoring.summary(rows)
        result.update(new_timing_requests=4, policy=bundle["policy"], posthoc_same_six=True, timing=timings)
        scoring.publish(root, root / "quality-six", rows, result, config["archive"] + "/quality-six")
        save(root / "status.json", dict(stage="model_work_complete_gpu_released"))
        original.publish(config, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True, confirmation_release_authority=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    cfg = read(a.config)
    try:
        if a.mode == "prepare":
            print(json.dumps(prepare(cfg)), flush=True)
        else:
            run(cfg)
    except BaseException as e:
        save(Path(cfg["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
