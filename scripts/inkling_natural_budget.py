"""Single capped-only LongBench2 output-budget diagnostic; never promotion authority."""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

from scripts import inkling_linked_natural as original
from scripts import inkling_natural_coverage_score as source_score
from scripts.inkling_confirmation_release import MINI_REVISION, SMALL_REVISION, verify_deployment
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_large import complete_priority
from scripts.inkling_linked_screen import CHECKPOINT, digest, receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_natural_quality_score import score_answer
from scripts.inkling_selective_timing_runner import run_profile

BUDGET = 2048
SCOPE = "natural-linked3072-output-budget2048-v1"
SOURCE_RUNTIME = "235fa72afea758df14d3124c34aa5d7c9e5766dd61384299945c29082fcb6cbc"
SOURCE_DECLARATION = "59fb690d92dbff2bfe1fbafa1f9e5bfb5016e1f318fccce195e003953b9a65e2"
MAPPER = "93df63701b0e8b7be207e318271e84ac57cdddb5022e9fd0753cce8009677cf7"
WINDOWS = (65536, 131072, 262144)
ARMS = ("mini", "small", "linked_mapped", "linked_evidence_only")


def save_frozen(path, value):
    """Resume a CPU-only pre-forward wait without rewriting its immutable intent."""
    if path.exists():
        if read(path) != value:
            raise ValueError("existing request freeze differs; no automatic replacement")
    else:
        save(path, value, exclusive=True)


def prefix_check(old, new):
    common = min(len(old), len(new))
    mismatch = next((i for i in range(common) if old[i] != new[i]), None)
    if mismatch is None and len(new) < len(old):
        mismatch = len(new)
    return dict(
        matches_original_prefix=mismatch is None,
        original_prefix_tokens=len(old),
        new_tokens=len(new),
        first_divergent_position=mismatch,
        old_token=None if mismatch is None or mismatch >= len(old) else old[mismatch],
        new_token=None if mismatch is None or mismatch >= len(new) else new[mismatch],
    )


def select_requests(rows):
    """Selection reads completion status and physical tokens, never correctness."""
    if len(rows) != 6 or len({row["uid"] for row in rows}) != 6:
        raise ValueError("need six distinct original UIDs")
    requests = []
    reused = []
    for row in sorted(rows, key=lambda r: r["uid"]):
        for arm in ARMS:
            answer = row["answers"][arm]
            finish = answer["finish"]
            tokens = answer["raw_output_ids"]
            if finish == "length":
                if len(tokens) != 128:
                    raise ValueError("length finish is not the original128-token cap")
                requests.append(dict(uid=row["uid"], arm=arm))
            elif finish == "stop" and 0 < len(tokens) <= 128:
                reused.append(dict(uid=row["uid"], arm=arm))
            else:
                raise ValueError("source answer lacks clean stop or verified cap")
    if len(requests) + len(reused) != 24:
        raise ValueError("need four source arms on exactly six originals")
    return requests, reused


def verify_source(source):
    out = source / "quality-six"
    receipt = read(out / "verified.json")
    assert receipt["readback_verified"] and read(source / "status.json")["stage"] == "complete"
    for name, pin in receipt["files"].items():
        assert sha(out / name) == pin
    for name, pin in read(out / "source-hashes.json").items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts and sha(source / name) == pin
    assert (
        digest(read(source / "runtime-only.json")) == SOURCE_RUNTIME
        and digest(read(source / "predeclaration.json")) == SOURCE_DECLARATION
    )
    saved = {r["uid"]: r for r in map(json.loads, (out / "paired.jsonl").read_text().splitlines())}
    verified = []
    for window in WINDOWS:
        rows, _ = source_score.score_window(source, window)
        for row in rows:
            prior = saved[row["uid"]]
            assert row["question"] == prior["question"] and row["gold"] == prior["gold"]
            for arm in ARMS:
                assert row["answers"][arm] == prior["answers"][arm]
        verified.extend(rows)
    assert len(verified) == 6 and len({r["uid"] for r in verified}) == 6
    references = read(source / "offline-scoring/references.json")
    assert all(
        r["spec"]["budget_first"] == BUDGET and r["spec"]["budget_retry"] == 4096 and r["scorer"] == "letter"
        for r in references
    )
    return verified


def native_inputs(original_bundle, jobs):
    body = dict(original_bundle["plan"])
    body.pop("plan_sha256")
    body["items"] = [dict(j, generation=dict(j["generation"], max_tokens=BUDGET)) for j in jobs]
    body["source_original_plan_sha256"] = original_bundle["plan"]["plan_sha256"]
    body["budget_only_diagnostic"] = SCOPE
    plan = dict(body, plan_sha256=digest(body))
    return dict(original=original_bundle, plan=plan, budget=BUDGET)


def summarize(rows):
    views = {}
    for view in ("cap128", "cap2048"):
        full = sum(r[view]["small"]["score"] == 1 for r in rows)
        lost = sum(r[view]["small"]["score"] == 1 and r[view]["linked_mapped"]["score"] != 1 for r in rows)
        views[view] = dict(
            n=6,
            mean_score={a: sum(r[view][a]["score"] for r in rows) / 6 for a in ARMS},
            native_full_credit=full,
            lost_native_full_credit=lost,
            native_full_credit_retained=(full - lost) / full if full else None,
            mapped_minus_native_pp=100
            * sum(r[view]["linked_mapped"]["score"] - r[view]["small"]["score"] for r in rows)
            / 6,
            mapped_minus_passage_pp=100
            * sum(r[view]["linked_mapped"]["score"] - r[view]["linked_evidence_only"]["score"] for r in rows)
            / 6,
            length_capped_by_arm={a: sum(r[view][a]["finish"] == "length" for r in rows) for a in ARMS},
        )
    return dict(
        complete=True,
        scope=SCOPE,
        n=6,
        views=views,
        new_answer_requests=sum(not x["reused"] for r in rows for x in r["provenance"].values()),
        clean_stop_reused=sum(x["reused"] for r in rows for x in r["provenance"].values()),
        prefix_divergence_by_arm={
            a: sum(
                not r["provenance"][a]["reused"] and not r["provenance"][a]["prefix"]["matches_original_prefix"]
                for r in rows
            )
            for a in ARMS
        },
        retry_budget_used=False,
        promotion_authority=False,
        prospective_release_authority=False,
        original_sealed_access=False,
        selection_rule="finish=length only; correctness never selects a rerun",
        causal_caveat="A diverged token prefix weakens attribution to completion budget; all original and rerun answers remain visible.",
        uncertainty="Six fixed natural documents; tiny native-full denominators must be shown, including zero.",
    )


def publish_quality(root, rows):
    out = root / "quality-six"
    out.mkdir(exist_ok=True)
    summary = summarize(rows)
    save(out / "summary.json", summary)
    for name, values in [("paired.jsonl", rows), ("interesting.jsonl", [r for r in rows if r["flags"]])]:
        (out / name).write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in values))
    save(
        out / "source-hashes.json",
        {
            str(p.relative_to(root)): sha(p)
            for p in root.rglob("*.json")
            if not p.is_relative_to(root / "code")
            and not p.is_relative_to(out)
            and p.name not in {"status.json", "verified.json"}
        },
    )
    cfg = read(root / "config.json")
    names = ["summary.json", "paired.jsonl", "interesting.jsonl", "source-hashes.json"]
    for name in names:
        publish_file(out / name, cfg["archive"] + "/quality-six/" + name)
    save(
        out / "verified.json",
        dict(
            readback_verified=True,
            files={n: sha(out / n) for n in names},
            promotion_authority=False,
            prospective_release_authority=False,
        ),
    )
    publish_file(out / "verified.json", cfg["archive"] + "/quality-six/verified.json")
    return summary


def run(config):
    root = Path(config["output"])
    source = Path(config["source_root"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        registration = read(root / "registration.json")
        assert digest(registration) == config["registration_sha256"]
        publish_file(root / "registration.json", config["archive"] + "/freeze/registration.json")
        publish_file(root / "config.json", config["archive"] + "/freeze/config.json")
        save(root / "status.json", dict(stage="waiting_original_six_and_priority_jobs", model_queries=0))
        while not (
            (source / "quality-six/verified.json").exists()
            and (source / "status.json").exists()
            and read(source / "status.json")["stage"] == "complete"
            and all(complete_priority(Path(p)) for p in config["priority_status"])
        ):
            time.sleep(30)
        old_rows = verify_source(source)
        requests, reused = select_requests(old_rows)
        old = {r["uid"]: r for r in old_rows}
        bundle = read(source / "runtime-only.json")
        jobs = {j["uid"]: j for j in bundle["natural"]["plan"]["items"]}
        refs = {r["uid"]: r for r in read(source / "offline-scoring/references.json")}
        freeze = dict(
            source_quality_receipt_sha256=sha(source / "quality-six/verified.json"),
            source_runtime_sha256=SOURCE_RUNTIME,
            registration_sha256=digest(registration),
            requests=requests,
            reused_clean_stops=reused,
            selection_uses_correctness=False,
            budget=BUDGET,
            new_timing_requests=0,
            promotion_authority=False,
            prospective_release_authority=False,
        )
        save_frozen(root / "request-freeze.json", freeze)
        save(root / "quality-gate.json", freeze)
        publish_file(root / "request-freeze.json", config["archive"] + "/request-freeze.json")
        original.stage_offline(Path(config["frozen_inputs"]), root)
        save(root / "original-runtime.json", bundle)
        (root / "original-paired.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in old_rows))
        if requests:
            save_frozen(
                root / "release-intent.json",
                dict(
                    request_freeze_sha256=sha(root / "request-freeze.json"),
                    max_new_answers=len(requests),
                    no_prospective_release=True,
                ),
            )
        answers = {}
        provenance = {}
        phase_costs = []
        for window in WINDOWS:
            selected = [j for j in jobs.values() if j["declared_window"] == window]
            folder = root / str(window)
            folder.mkdir(exist_ok=True)
            for role in ("mini", "small"):
                pending = [j for j in selected if dict(uid=j["uid"], arm=role) in requests]
                if not pending:
                    continue
                inputs = folder / (role + "-runtime.json")
                native = native_inputs(bundle["natural"], pending)
                save(inputs, native)
                needed = max(window + 1, max(len(j["boundary"]["input_ids"]) + BUDGET for j in pending))
                cfg = dict(
                    config,
                    inputs=str(inputs),
                    backend_module="kvt_vllm.inkling_natural_budget_native",
                    native_case_count=len(pending),
                    stock_case_count=len(pending),
                    stock_timing=False,
                    stock_full_answers=True,
                    stock_answer_budget=BUDGET,
                    maximum_answer_seconds=600,
                    stock_container_prefix="inkling-natural-budget-stock",
                )
                save(
                    root / "status.json",
                    dict(
                        stage="queued_native_budget_reruns",
                        window=window,
                        role=role,
                        n=len(pending),
                        actual_max_model_len=needed,
                    ),
                )
                start = time.monotonic()
                active = None
                try:
                    with original.common.acquire(config, root):
                        active = time.monotonic()
                        if role == "mini":
                            original.common.standalone(
                                cfg,
                                dict(length=window, standalone_mini_kv_bytes=16 * 2**30, native_max_model_len=needed),
                                root,
                                "mini",
                            )
                        else:
                            original.stock(cfg, dict(length=window, native_max_model_len=needed), root, native)
                finally:
                    phase_costs.append(
                        dict(
                            window=window,
                            role=role,
                            requests=len(pending),
                            queue_plus_phase_ms=1000 * (time.monotonic() - start),
                            active_phase_ms=1000 * (time.monotonic() - active) if active is not None else None,
                            max_model_len=needed,
                        )
                    )
                    save(root / "phase-costs.json", phase_costs)
                for job in pending:
                    uid = job["uid"]
                    actual = dict(job, generation=dict(job["generation"], max_tokens=BUDGET))
                    if role == "mini":
                        path = (
                            root
                            / "standalone"
                            / str(window)
                            / "mini/measurements"
                            / (digest([uid, "answer", "standalone-mini"]) + ".json")
                        )
                        raw = read(path)
                        assert raw["generation"] == actual["generation"]
                        deployment = None
                        revision = MINI_REVISION
                    else:
                        directory = root / "stock-small" / str(window)
                        path = directory / "answers" / (digest(uid) + ".json")
                        raw = read(path)
                        deployment = read(directory / "deployment.json")
                        revision = SMALL_REVISION
                    new = score_answer(
                        raw,
                        actual,
                        refs[uid],
                        role,
                        job["boundary"]["input_ids"],
                        revision,
                        stock_deployment=deployment,
                        generation_cap=BUDGET,
                    )
                    answers[(uid, role)] = new
                    provenance[(uid, role)] = dict(
                        reused=False,
                        path=str(path),
                        sha256=sha(path),
                        actual_generation_cap=BUDGET,
                        prefix=prefix_check(old[uid]["answers"][role]["raw_output_ids"], new["raw_output_ids"]),
                        measured_native_answer_ms=raw.get("answer_end_to_end_ms"),
                        native_stream_profile=raw.get("stream_profile"),
                        native_first_token_ms=raw.get("answer_streamed_first_token_ms"),
                    )
            candidate = [
                dict(uid=r["uid"], arm=r["arm"].removeprefix("linked_"))
                for r in requests
                if r["uid"] in {j["uid"] for j in selected} and r["arm"].startswith("linked_")
            ]
            if candidate:
                for request in candidate:
                    prior = old[request["uid"]]["answers"]["linked_" + request["arm"]]
                    if len(prior["raw_request"]["terminal"]["actual_input_ids"]) + BUDGET > 8192:
                        raise ValueError("unchanged candidate prompt plus2048 exceeds receiver capacity")
                inputs = folder / "candidate-runtime.json"
                save(inputs, dict(bundle, requests=candidate, budget=BUDGET))
                nmap = sum(r["arm"] == "mapped" for r in candidate)
                cfg = dict(
                    config,
                    inputs=str(inputs),
                    backend_module="kvt_vllm.inkling_natural_budget_runtime",
                    separate_profile_stores=True,
                    panel_intent=dict(
                        planned_prompt_ids=sorted({r["uid"] for r in candidate}),
                        planned_native_controls=len(candidate) - nmap,
                        planned_selective_requests=nmap,
                        planned_native_fallback_requests=0,
                        additional_native_head_captures=nmap,
                        bounded_donor_forwards=nmap,
                        planned_candidate_arm="capped-only-linked3072",
                        max_donor_tokens=1024,
                        planned_answer_requests=len(candidate),
                        planned_timing_requests=0,
                        promotion_authority=False,
                    ),
                )
                save(root / "status.json", dict(stage="queued_linked_budget_reruns", window=window, n=len(candidate)))
                with original.common.acquire(config, root):
                    run_profile(
                        cfg,
                        dict(
                            length=window,
                            small_kv_bytes=13 * 2**30,
                            mini_kv_bytes=6 * 2**30,
                            receiver_max_model_len=8192,
                        ),
                        root,
                    )
                assert read(root / "profiles" / str(window) / "outcome.json")["status"] == "complete"
                directory = root / "profiles" / str(window) / "measurements"
                deployment = read(directory / "deployment.json")
                identity = verify_deployment(
                    dict(deployment, batch_size=1), dict(donor_policy=deployment["policy"]), mini_world=4
                )
                assert deployment["adapter_id"] == MAPPER and digest([deployment["policy"], CHECKPOINT]) == MAPPER
                for request in candidate:
                    uid = request["uid"]
                    arm = request["arm"]
                    key = "linked_" + arm
                    job = jobs[uid]
                    path = directory / (digest([uid, arm]) + ".json")
                    raw = read(path)
                    frozen = bundle["freeze"][uid]
                    assert (
                        raw["generation"] == dict(max_tokens=BUDGET, temperature=0, seed=42)
                        and raw["budget_request_manifest_sha256"] == sha(inputs)
                        and raw["deployment_sha256"] == identity
                    )
                    if arm == "mapped":
                        target = verify_mapped_answer(
                            receiver_proof_view(raw, deployment, timing=False),
                            dict(
                                bounded_donor_ids_sha256=frozen["donor"],
                                bounded_donor_tokens=1024,
                                forced_receiver_ids_sha256=frozen["receiver"],
                                forced_native_evidence_spans=frozen["spans"],
                            ),
                            MAPPER,
                        )
                    else:
                        target = raw["actual_target_input_ids"]
                        assert digest(target) == frozen["control"] and not raw["terminal"]["load_receipts"]
                    new = score_answer(
                        raw,
                        dict(job, generation=dict(job["generation"], max_tokens=BUDGET)),
                        refs[uid],
                        key,
                        target,
                        SMALL_REVISION,
                        generation_cap=BUDGET,
                    )
                    assert target == old[uid]["answers"][key]["raw_request"]["terminal"]["actual_input_ids"]
                    answers[(uid, key)] = new
                    provenance[(uid, key)] = dict(
                        reused=False,
                        path=str(path),
                        sha256=sha(path),
                        actual_generation_cap=BUDGET,
                        prefix=prefix_check(old[uid]["answers"][key]["raw_output_ids"], new["raw_output_ids"]),
                    )
        paired = []
        for uid, row in old.items():
            after = {}
            proof = {}
            flags = []
            for arm in ARMS:
                if (uid, arm) in answers:
                    after[arm] = answers[(uid, arm)]
                    proof[arm] = provenance[(uid, arm)]
                else:
                    assert dict(uid=uid, arm=arm) in reused
                    after[arm] = row["answers"][arm]
                    proof[arm] = dict(
                        reused=True,
                        actual_generation_cap=128,
                        evaluation_cap=2048,
                        reason="clean stop; unchanged original input/protocol",
                        source_quality_receipt_sha256=freeze["source_quality_receipt_sha256"],
                    )
                if not proof[arm]["reused"] and not proof[arm]["prefix"]["matches_original_prefix"]:
                    flags.append(arm + ":prefix_diverged")
                if after[arm]["score"] != row["answers"][arm]["score"]:
                    flags.append(arm + ":score_changed_after_budget_extension")
                if after[arm]["finish"] == "length":
                    flags.append(arm + ":still_length_capped")
            if after["small"]["score"] == 1 and after["linked_mapped"]["score"] != 1:
                flags.append("lost_native_full_credit_at2048")
            paired.append(
                dict(
                    uid=uid,
                    question=row["question"],
                    gold=row["gold"],
                    declared_window=row["declared_window"],
                    original_input_ids_sha256=row["original_input_ids_sha256"],
                    cap128={a: row["answers"][a] for a in ARMS},
                    cap2048=after,
                    provenance=proof,
                    flags=flags,
                )
            )
        assert len(paired) == 6 and len(answers) == len(requests)
        result = publish_quality(root, paired)
        save(root / "status.json", dict(stage="model_work_complete_gpu_released", new_answer_requests=len(requests)))
        original.publish(config, root)
        save(
            root / "status.json",
            dict(
                stage="complete",
                readback_verified=True,
                new_answer_requests=len(requests),
                clean_stops_reused=len(reused),
                promotion_authority=False,
                prospective_release_authority=False,
            ),
        )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        run(c)
    except BaseException as exc:
        save(
            Path(c["output"]) / "status.json",
            dict(
                stage="failed",
                error=repr(exc),
                automatic_retry=False,
                promotion_authority=False,
                prospective_release_authority=False,
            ),
        )
        if (Path(c["output"]) / "request-freeze.json").exists():
            original.publish(c, Path(c["output"]))
        raise
