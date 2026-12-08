"""Five capped-only reranker answer replays; frozen selection and no new native queries."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_linked_screen import digest
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_query_likelihood_run import backup, wait_priority
from scripts.inkling_selective_timing_runner import run_profile

SOURCE_DECL = "0aaaf729a63ff30b1241c794f4239d21988de9b2dd8c95374b0d0866d97be86b"
SOURCE_RUNTIME = "3b3a22c8afe633c69c6d258aaba804c7220da1fa87636e4d9e56f81ed8b7c838"
SOURCE_QUALITY = "202e1f25a58d920d10d96ad59ac7f29a87868f16dc90596871ff4116e7df4c94"
SCOPE = "natural-query-likelihood-output-budget2048-v1"


def prepare(config):
    source = Path(config["source_root"])
    root = Path(config["output"])
    bundle = read(source / "runtime-only.json")
    decl = read(source / "predeclaration.json")
    done = read(source / "complete.json")
    assert (
        digest(bundle) == SOURCE_RUNTIME and digest(decl) == SOURCE_DECL and done["complete"] and done["answers"] == 12
    )
    requests = []
    reused = []
    files = {}
    for job in bundle["natural"]["plan"]["items"]:
        for arm in ["mapped", "evidence_only"]:
            path = (
                source
                / "profiles"
                / str(job["declared_window"])
                / "measurements"
                / (digest([job["uid"], arm]) + ".json")
            )
            raw = read(path)
            response = raw["terminal"]["response"]
            tokens = raw["terminal"]["token_ids"]
            assert (
                raw["status"] == "ok"
                and raw["uid"] == job["uid"]
                and raw["arm"] == arm
                and response["raw_output_ids"] == tokens
            )
            item = dict(uid=job["uid"], arm=arm, prior_attempt_sha256=sha(path), prior_finish=response["finish"])
            if response["finish"] == "length":
                assert len(tokens) == 128
                requests.append(item)
            else:
                assert response["finish"] == "stop" and 0 < len(tokens) <= 128
                reused.append(item)
            files[str(path.relative_to(source))] = sha(path)
    assert len(requests) == 5 and len(reused) == 7
    requestset = [dict(uid=r["uid"], arm=r["arm"]) for r in requests]
    runtime = dict(bundle, budget=2048, requests=requestset)
    registration = dict(
        scope=SCOPE,
        source_runtime_sha256=SOURCE_RUNTIME,
        source_declaration_sha256=SOURCE_DECL,
        source_quality_receipt_sha256=SOURCE_QUALITY,
        source_files=files,
        requests=requests,
        reused=reused,
        n=6,
        new_answers=5,
        fixed_policy=bundle["policy"],
        source_receipt_selection_unchanged=True,
        new_rerank_model_queries=0,
        new_native_answers=0,
        only_generation_change=dict(max_tokens=[128, 2048]),
        temperature=0,
        seed=42,
        selection_uses_correctness=False,
        native_controls_source=config["native_budget_root"],
        all_new_answers_must_compare_original128_token_prefix=True,
        runtime_sha256=digest(runtime),
        promotion_authority=False,
        confirmation_release_authority=False,
    )
    for name in ["shortlists.json", "geometry.json", "selection-complete.json", "question-position-audit.json"]:
        shutil.copy2(source / name, root / ("original-" + name))
    save(root / "runtime-only.json", runtime, exclusive=True)
    save(root / "registration.json", registration, exclusive=True)
    save(
        root / "quality-gate.json",
        dict(
            registration_sha256=digest(registration),
            scientific_gate_applied=False,
            confirmation_release_authority=False,
        ),
    )
    return registration


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        registration = read(root / "registration.json")
        assert digest(registration) == config["registration_sha256"]
        bundle = read(root / "runtime-only.json")
        assert digest(bundle) == registration["runtime_sha256"]
        source = Path(config["source_root"])
        for name, pin in registration["source_files"].items():
            assert sha(source / name) == pin
        backup(config)
        for w in [65536, 131072, 262144]:
            wait_priority(config)
            jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == w]
            requests = [x for x in bundle["requests"] if x["uid"] in {j["uid"] for j in jobs}]
            if not requests:
                continue
            nmap = sum(x["arm"] == "mapped" for x in requests)
            cfg = dict(
                config,
                inputs=str(root / "runtime-only.json"),
                backend_module="kvt_vllm.inkling_query_likelihood_budget_runtime",
                separate_profile_stores=True,
                panel_intent=dict(
                    planned_prompt_ids=sorted({x["uid"] for x in requests}),
                    planned_native_controls=len(requests) - nmap,
                    planned_selective_requests=nmap,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=nmap,
                    bounded_donor_forwards=nmap,
                    planned_candidate_arm="capped-only-query-likelihood",
                    max_donor_tokens=1024,
                    planned_answer_requests=len(requests),
                    planned_timing_requests=0,
                    new_rerank_queries=0,
                ),
            )
            save(root / "status.json", dict(stage="queued_capped_reranker_answers", window=w, n=len(requests)))
            with acquire(config, root):
                wait_priority(config)
                run_profile(
                    cfg,
                    dict(length=w, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192),
                    root,
                )
            assert read(root / "profiles" / str(w) / "outcome.json")["status"] == "complete"
            backup(config)
        save(
            root / "complete.json",
            dict(
                complete=True,
                n=6,
                new_answers=5,
                reused_answers=7,
                new_rerank_queries=0,
                new_native_answers=0,
                registration_sha256=digest(registration),
                runtime_sha256=digest(bundle),
                confirmation_release_authority=False,
            ),
            exclusive=True,
        )
        save(root / "status.json", dict(stage="model_complete_waiting_native_budget_join"))
        backup(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        print(json.dumps(prepare(c) if a.mode == "prepare" else run(c)), flush=True)
    except BaseException as e:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
