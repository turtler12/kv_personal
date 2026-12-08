"""Six unchanged natural questions: reuse first, missing linked answers only, no release authority."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import time
from pathlib import Path

from scripts import inkling_linked_natural as old
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_confirmation_run import publish_file
from scripts.inkling_linked_screen import digest, read, sha
from scripts.inkling_selective_timing_runner import run_profile

WINDOWS = (65536, 131072, 262144)
SCOPE = "natural-linked-six-coverage-diagnostic-v1"
MODULE = "kvt_vllm.inkling_natural_coverage_runtime"
TERMINAL = {"complete", "failed", "error"}


def terminal(root):
    return (root / "status.json").exists() and read(root / "status.json").get("stage") in TERMINAL


def prepare(config):
    root = Path(config["output"])
    bundle, original = old.prepare(
        Path(config["frozen_inputs"]), Path(config["models"]) / "Mini/tokenizer.json", windows=WINDOWS
    )
    declaration = dict(
        original,
        format=SCOPE,
        runtime_sha256=digest(bundle),
        eligible_intervention_windows=list(WINDOWS),
        qualification=None,
        promotion_gates_waived_for_diagnostic_only=True,
        new_timing_requests=0,
        native_arms=["mini", "stock-small"],
        new_candidate_arms=["mapped", "evidence_only"],
        reuse_completed_answers=True,
        never_repeat_capped_answers=True,
        predecessor_roots=[config["original_natural_root"], config["linked_natural_root"]],
    )
    old.stage_offline(Path(config["frozen_inputs"]), root)
    for name, value in [("runtime-only.json", bundle), ("predeclaration.json", declaration)]:
        path = root / name
        if path.exists() and read(path) != value:
            raise ValueError("coverage pre-query freeze changed")
        if not path.exists():
            save(path, value)
    gate = dict(
        scope=SCOPE,
        declaration_sha256=digest(declaration),
        diagnostic_authorized=True,
        synthetic_speed_gate_applies=False,
        confirmation_release_authority=False,
        original_service_transfers=0,
        planned_unique_original_questions=6,
        new_timing_requests=0,
    )
    path = root / "quality-gate.json"
    if path.exists() and read(path) != gate:
        raise ValueError("coverage authorization receipt changed")
    if not path.exists():
        save(path, gate)
    return bundle, declaration


def existing_answer(directory, job, arm, expected):
    """A prior durable successful record is reused, including length-capped answers."""
    path = directory / (digest([job["uid"], arm]) + ".json")
    intent = path.with_name(path.stem + ".intent.json")
    if not path.exists():
        if intent.exists():
            raise ValueError("uncertain prior model attempt; no duplicate request")
        return None
    row = read(path)
    if (
        row.get("status") != "ok"
        or row.get("uid") != job["uid"]
        or row.get("arm") != arm
        or row.get("original_input_ids_sha256") != digest(job["boundary"]["input_ids"])
        or not row.get("forced_intervention")
        or row.get("qualifies_router_policy")
        or row.get("policy") != expected["policy"]
    ):
        raise ValueError("prior natural answer identity/policy invalid; no repeat")
    term = row["terminal"]
    if not 0 < len(term["token_ids"]) <= 128 or term["response"]["finish"] not in {"stop", "length"}:
        raise ValueError("prior answer lacks completion proof; no repeat")
    if arm == "mapped":
        if (
            row["selective"]["donor_input_ids_sha256"] != expected["donor"]
            or row["compact_input_ids_sha256"] != expected["receiver"]
        ):
            raise ValueError("prior linked selection changed")
    elif digest(row["actual_target_input_ids"]) != expected["control"] or term["load_receipts"]:
        raise ValueError("prior control selection changed")
    deployment = directory / "deployment.json"
    if not deployment.exists():
        raise ValueError("prior answer has no deployment")
    return dict(
        path=str(path), sha256=sha(path), deployment=str(deployment), deployment_sha256=sha(deployment), reused=True
    )


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle, declaration = read(root / "runtime-only.json"), read(root / "predeclaration.json")
        if digest(bundle) != declaration["runtime_sha256"]:
            raise ValueError("prepared coverage runtime changed")
        old.stage_offline(Path(config["frozen_inputs"]), root)
        if digest(declaration) != config["declaration_sha256"]:
            raise ValueError("configured immutable coverage declaration differs")
        # Freeze and back up exact inputs before any possible model work.
        for name in ("runtime-only.json", "predeclaration.json", "quality-gate.json", "config.json"):
            publish_file(root / name, config["archive"] + "/freeze/" + name)
        predecessors = [Path(config[k]) for k in ("original_natural_root", "linked_natural_root")]
        save(
            root / "status.json",
            dict(stage="waiting_original_and_gated_natural_terminal", confirmation_release_authority=False),
        )
        while not all(terminal(p) for p in predecessors):
            time.sleep(30)
        with contextlib.ExitStack() as stack:
            for predecessor in predecessors:
                handle = stack.enter_context((predecessor / "supervisor.lock").open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX)
            original, linked = predecessors
            source_config = read(original / "config.json")
            native_bundle = bundle["natural"]
            if read(original / "runtime-only.json") != native_bundle:
                raise ValueError("original native population changed")
            save(root / "native-runtime.json", native_bundle)
            for window in WINDOWS:
                folder = root / str(window)
                folder.mkdir(exist_ok=True)
                jobs = [j for j in native_bundle["plan"]["items"] if j["declared_window"] == window]
                references = {}
                for role in ("mini", "stock-small"):
                    source = old.phase_directory(original, window, role)
                    state = old.reference_state(source)
                    if state == "missing":
                        source = old.phase_directory(root, window, role)
                        state = old.reference_state(source)
                        if state == "missing":
                            cfg = dict(
                                source_config,
                                code=config["code"],
                                inputs=str(root / "native-runtime.json"),
                                output=str(root),
                                native_case_count=2,
                                stock_case_count=2,
                                stock_full_answers=True,
                                stock_timing=False,
                                standalone_batch_tokens=1024,
                                stock_container_prefix="inkling-natural-coverage-native",
                                backend_module="kvt_vllm.inkling_natural_quality_runtime",
                                mini_port=config["mini_port"],
                                small_port=config["small_port"],
                                stock_port=config["stock_port"],
                                shared_directory=config["shared_directory"],
                            )
                            spec = next(p for p in source_config["profiles"] if p["length"] == window)
                            save(root / "status.json", dict(stage="waiting_missing_native", window=window, role=role))
                            with old.common.acquire(config, root):
                                if role == "stock-small":
                                    old.stock(cfg, spec, root, native_bundle)
                                else:
                                    old.common.standalone(cfg, spec, root, role)
                    if old.reference_state(source) != "complete":
                        raise ValueError("native answers incomplete")
                    old.validate_reference(
                        source, role, jobs, config["revisions"]["small" if role == "stock-small" else role]
                    )
                    references[role] = dict(
                        original_path=str(source), files=old.snapshot(source, folder / "references" / role)
                    )
                save(folder / "reference-reuse.json", references)
                ledger, pending = {}, []
                for job in jobs:
                    for arm in ("mapped", "evidence_only"):
                        prior = existing_answer(
                            linked / "profiles" / str(window) / "measurements",
                            job,
                            arm,
                            dict(bundle["freeze"][job["uid"]], policy=declaration["policy"]),
                        )
                        key = digest([job["uid"], arm])
                        if prior:
                            ledger[key] = dict(prior, uid=job["uid"], arm=arm)
                        else:
                            pending.append(dict(uid=job["uid"], arm=arm))
                save(
                    folder / "reuse-before-forward.json",
                    dict(existing=ledger, pending=pending, confirmation_release_authority=False, new_timing_requests=0),
                )
                if pending:
                    inputs = folder / "request-runtime.json"
                    expected = dict(bundle, requests=pending)
                    if inputs.exists() and read(inputs) != expected:
                        raise ValueError("previous missing-request set changed")
                    save(inputs, expected)
                    mapped_n = sum(r["arm"] == "mapped" for r in pending)
                    cfg = dict(
                        config,
                        inputs=str(inputs),
                        backend_module=MODULE,
                        separate_profile_stores=True,
                        panel_intent=dict(
                            planned_prompt_ids=[r["uid"] for r in pending],
                            planned_native_controls=sum(r["arm"] == "evidence_only" for r in pending),
                            planned_selective_requests=mapped_n,
                            planned_native_fallback_requests=0,
                            additional_native_head_captures=mapped_n,
                            bounded_donor_forwards=mapped_n,
                            planned_candidate_arm="forced-linked-answer",
                            max_donor_tokens=1024,
                            new_timing_requests=0,
                            confirmation_release_authority=False,
                        ),
                    )
                    save(
                        root / "status.json",
                        dict(stage="waiting_missing_linked_answers", window=window, n=len(pending)),
                    )
                    with old.common.acquire(config, root):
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
                    if read(root / "profiles" / str(window) / "outcome.json")["status"] != "complete":
                        raise ValueError("coverage profile incomplete; no retry")
                    for request in pending:
                        job = next(j for j in jobs if j["uid"] == request["uid"])
                        record = existing_answer(
                            root / "profiles" / str(window) / "measurements",
                            job,
                            request["arm"],
                            dict(bundle["freeze"][job["uid"]], policy=declaration["policy"]),
                        )
                        if record is None:
                            raise ValueError("new answer missing")
                        ledger[digest([job["uid"], request["arm"]])] = dict(record, **request, reused=False)
                # Immutable local snapshots preserve even reused records if upstream cleanup occurs.
                for key, record in ledger.items():
                    target = folder / "answers" / key
                    target.mkdir(parents=True, exist_ok=True)
                    for field, name in (("path", "record.json"), ("deployment", "deployment.json")):
                        import shutil

                        source = Path(record[field])
                        dest = target / name
                        if dest.exists() and sha(dest) != sha(source):
                            raise ValueError("answer snapshot changed")
                        if not dest.exists():
                            shutil.copy2(source, dest)
                        record[field] = str(dest)
                save(folder / "answer-ledger.json", ledger)
                save(
                    folder / "model-complete.json",
                    dict(
                        complete=True,
                        n=2,
                        answers=4,
                        new_candidate_answers=len(pending),
                        reused_candidate_answers=len(ledger) - len(pending),
                        service_transfer_n=0,
                        confirmation_release_authority=False,
                    ),
                )
        save(root / "status.json", dict(stage="model_work_complete_gpu_released", confirmation_release_authority=False))
        old.publish(config, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True, confirmation_release_authority=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    if args.mode == "prepare":
        _, decl = prepare(cfg)
        print(digest(decl))
    else:
        try:
            run(cfg)
        except BaseException as error:
            save(Path(cfg["output"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
            raise
