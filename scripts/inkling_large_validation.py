"""Conditional once-only validation of frozen8192 evidence on six disjoint natural documents."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import time
from pathlib import Path

from scripts import inkling_linked_natural as original
from scripts import inkling_natural_coverage as coverage
from scripts import inkling_natural_coverage_score as scoring
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_screen import CHECKPOINT, digest
from scripts.inkling_selective_timing_runner import run_profile

PLAN = "d9044672bae53b3fa8793c459e695d5b1b78a444231d73d468c60a595f4ce1bb"
ROUTES = "4bfff82060372dd0d3681de2e276df2cc93a50ecba2ecdf72fbc713f40c65236"
SCOPE = "prospective-natural8192-six-v1"
WINDOWS = (65536, 131072, 262144)
SELECTOR = "755983bc904c506f048aedcc8ff008455e3f94a329d1cf59e2aa8fe6775e6166"
MAPPER = "879eb645130615c209db43ba6fbf03185501e5de7221aa0c87903b57ccece60a"
DEVELOPMENT_RUNTIME = "fabacf9ea7284ca7532e656e1979d8da9b9a79bdd74af49a98c7a8b5c9e884d1"


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_large_validation_native import validate
    from kvt_vllm.inkling_linked_large_evidence import POLICY, select

    root = Path(config["output"])
    frozen = Path(config["frozen_inputs"])
    manifest = read(frozen / "manifest.json")
    for name, pin in manifest["files"].items():
        assert Path(name).name == name and sha(frozen / name) == pin
    assert sha(Path(select.__code__.co_filename)) == SELECTOR and digest([POLICY, CHECKPOINT]) == MAPPER
    natural = {
        k: read(frozen / name)
        for k, name in [
            ("plan", "runtime-plan.json"),
            ("routes", "routes.json"),
            ("index", "index.json"),
            ("predeclaration", "predeclaration.json"),
        ]
    }
    tok = Tokenizer.from_file(str(Path(config["models"]) / "Mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    freeze = {}
    geometry = {}
    for window in WINDOWS:
        jobs, _ = validate(natural, window)
        for job in jobs:
            a = select(job, tok)
            m = a["memory"]
            s = a["selective"]
            receiver = a["boundary"]["input_ids"]
            control = a["replay"]["compressed_input_ids"]
            required = max(len(receiver), len(control)) + 128
            assert required <= 16384 and len(s["donor_input_ids"]) <= 1024 and len(m["bins"]) == 32
            freeze[job["uid"]] = dict(
                donor=digest(s["donor_input_ids"]),
                receiver=digest(receiver),
                control=digest(control),
                spans=m["native_evidence_spans"],
            )
            geometry[job["uid"]] = dict(
                window=window,
                original_tokens=len(job["boundary"]["input_ids"]),
                receiver_tokens=len(receiver),
                control_tokens=len(control),
                required_capacity=required,
                donor_tokens=len(s["donor_input_ids"]),
                evidence_tokens=m["native_evidence_tokens"],
                translated_slots=32,
            )
    bundle = dict(natural=natural, freeze=freeze, windows=list(WINDOWS), policy=POLICY)
    declaration = dict(
        format=SCOPE,
        plan_sha256=PLAN,
        routes_sha256=ROUTES,
        runtime_sha256=digest(bundle),
        input_manifest_sha256=sha(frozen / "manifest.json"),
        exclusion_lineage_sha256=sha(frozen / "exclusion-lineage.json"),
        selector_sha256=SELECTOR,
        policy=POLICY,
        mapper_sha256=MAPPER,
        qualification=None,
        confirmation_release_authority=False,
        prospective=True,
        independent_of_original_sealed64=True,
        unique_original_questions=6,
        distinct_new_documents=6,
        generation=dict(max_tokens=128, temperature=0, seed=42),
        native_arms=["mini", "stock-small"],
        new_mapped_answers=6,
        new_identical_evidence_answers=6,
        new_native_answers=12,
        new_timing_requests=0,
        conditional_gate=dict(
            source_runtime_sha256=DEVELOPMENT_RUNTIME,
            all_six_average_gap_min=-0.03,
            native_full_credit_retention_min=0.95,
            native_full_credit_min=1,
            same_length_stock_speedup_min=1.5,
        ),
        model_calls_before_release=0,
    )
    original.stage_offline(frozen, root)
    for name, value in [
        ("runtime-only.json", bundle),
        ("native-runtime.json", natural),
        ("predeclaration.json", declaration),
        ("geometry.json", geometry),
    ]:
        p = root / name
        if p.exists() and read(p) != value:
            raise ValueError("prospective immutable bytes changed")
        if not p.exists():
            save(p, value)
    return declaration


def gate(source):
    out = source / "quality-six"
    receipt = read(out / "verified.json")
    assert receipt["readback_verified"]
    for name, pin in receipt["files"].items():
        assert sha(out / name) == pin
    for name, pin in read(out / "source-hashes.json").items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts and sha(source / name) == pin
    assert digest(read(source / "runtime-only.json")) == DEVELOPMENT_RUNTIME
    summary = read(out / "summary.json")
    rows = [json.loads(s) for s in (out / "paired.jsonl").read_text().splitlines()]
    assert summary["complete"] and summary["n"] == 6 and len(rows) == 6 and len({r["uid"] for r in rows}) == 6
    expected = {j["uid"] for j in read(source / "runtime-only.json")["natural"]["plan"]["items"]}
    assert {r["uid"] for r in rows} == expected
    full = sum(r["answers"]["small"]["score"] == 1 for r in rows)
    lost = sum(r["answers"]["small"]["score"] == 1 and r["answers"]["linked_mapped"]["score"] != 1 for r in rows)
    gap = sum(r["answers"]["linked_mapped"]["score"] - r["answers"]["small"]["score"] for r in rows) / 6
    speed = [
        dict(window=w, ratio=read(source / str(w) / "timing-comparison.json")["stock_over_genuine_total"])
        for w in (131072, 262144)
    ]
    passed = full >= 1 and (full - lost) / full >= 0.95 and gap >= -0.03 and any(r["ratio"] >= 1.5 for r in speed)
    return dict(
        passed=passed,
        genuine_n=6,
        native_full_credit=full,
        lost_native_full_credit=lost,
        average_gap=gap,
        stock_speed=speed,
        source_receipt_sha256=sha(out / "verified.json"),
        source_runtime_sha256=DEVELOPMENT_RUNTIME,
        original_global_confirmation_consumed=False,
    )


def run(config):
    root = Path(config["output"])
    source = Path(config["development_root"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        bundle = read(root / "runtime-only.json")
        decl = read(root / "predeclaration.json")
        assert digest(decl) == config["declaration_sha256"] and digest(bundle) == decl["runtime_sha256"]
        for name in ("runtime-only.json", "native-runtime.json", "predeclaration.json", "geometry.json", "config.json"):
            publish_file(root / name, config["archive"] + "/freeze/" + name)
        save(
            root / "status.json",
            dict(stage="waiting_frozen_larger_evidence_six_gate", model_queries=0, original_sealed_access=False),
        )
        while (
            not (source / "quality-six/status.json").exists()
            or read(source / "quality-six/status.json")["stage"] != "complete"
            or not (source / "status.json").exists()
            or read(source / "status.json").get("stage") != "complete"
            or not read(source / "status.json").get("readback_verified")
        ):
            time.sleep(30)
        verdict = gate(source)
        save(root / "qualification.json", verdict, exclusive=True)
        publish_file(root / "qualification.json", config["archive"] + "/qualification.json")
        if not verdict["passed"]:
            save(
                root / "status.json",
                dict(stage="rejected_complete_development", model_queries=0, original_sealed_access=False),
            )
            return
        intent = dict(
            qualification_sha256=sha(root / "qualification.json"),
            declaration_sha256=digest(decl),
            plan_sha256=PLAN,
            mapper_sha256=MAPPER,
            new_answers=24,
            unique_uids=6,
            no_original_confirmation_release=True,
        )
        save(root / "release-intent.json", intent, exclusive=True)
        publish_file(root / "release-intent.json", config["archive"] + "/release-intent.json")
        save(root / "quality-gate.json", intent)
        rows = []
        for window in WINDOWS:
            folder = root / str(window)
            folder.mkdir(exist_ok=True)
            jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == window]
            native_cfg = dict(
                config,
                inputs=str(root / "native-runtime.json"),
                backend_module="kvt_vllm.inkling_large_validation_native",
                native_case_count=2,
                stock_case_count=2,
                stock_full_answers=True,
                stock_timing=False,
                stock_container_prefix="inkling-large-validation-stock",
            )
            refs = {}
            for role in ("mini", "stock-small"):
                save(root / "status.json", dict(stage="queued_native_reference", window=window, role=role))
                with original.common.acquire(config, root):
                    if role == "mini":
                        original.common.standalone(
                            native_cfg, dict(length=window, standalone_mini_kv_bytes=16 * 2**30), root, "mini"
                        )
                    else:
                        original.stock(native_cfg, dict(length=window), root, bundle["natural"])
                d = original.phase_directory(root, window, role)
                assert original.reference_state(d) == "complete"
                original.validate_reference(
                    d, role, jobs, config["revisions"]["mini" if role == "mini" else "small"], plan_sha256=PLAN
                )
                refs[role] = dict(original_path=str(d), files=original.snapshot(d, folder / "references" / role))
            save(folder / "reference-reuse.json", refs)
            cfg = dict(
                config,
                inputs=str(root / "runtime-only.json"),
                backend_module="kvt_vllm.inkling_large_validation_runtime",
                separate_profile_stores=True,
                panel_intent=dict(
                    planned_prompt_ids=[j["uid"] for j in jobs],
                    planned_native_controls=2,
                    planned_selective_requests=2,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=2,
                    bounded_donor_forwards=2,
                    planned_candidate_arm="prospective-forced-linked8192",
                    max_donor_tokens=1024,
                    planned_timing_requests=0,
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
                    target.mkdir(parents=True)
                    for field, name in [("path", "record.json"), ("deployment", "deployment.json")]:
                        shutil.copy2(record[field], target / name)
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
            paired, result = scoring.score_window(
                root, window, scope=SCOPE, mapper=MAPPER, plan_sha256=PLAN, routes_sha256=ROUTES
            )
            result.update(prospective=True, new_timing_requests=0, quality_gate_waived_for_diagnostic=False)
            scoring.publish(
                root, folder / "quality", paired, result, config["archive"] + "/" + str(window) + "/quality"
            )
            rows.extend(paired)
        result = scoring.summary(rows)
        full = result["native_full_credit"]
        lost = result["forced_lost_native_full_credit"]
        gap = result["mean_score"]["linked_mapped"] - result["mean_score"]["small"]
        result["prospective_point_threshold_met"] = full >= 1 and (full - lost) / full >= 0.95 and gap >= -0.03
        result["quality_gate_waived_for_diagnostic"] = False
        result.update(
            prospective=True, validation_plan_sha256=PLAN, new_native_answers=12, not_original_sealed_panel=True
        )
        scoring.publish(root, root / "quality-six", rows, result, config["archive"] + "/quality-six")
        save(root / "status.json", dict(stage="model_work_complete_gpu_released"))
        original.publish(config, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True, original_sealed_access=False))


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
    except BaseException as exc:
        save(Path(cfg["output"]) / "status.json", dict(stage="failed", error=repr(exc), automatic_retry=False))
        raise
