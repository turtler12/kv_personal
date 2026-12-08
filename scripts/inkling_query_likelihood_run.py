"""Frozen six-case query-likelihood rerank/QA pipeline, primary lease and JSON mirror."""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_linked_large import complete_priority
from scripts.inkling_linked_screen import CHECKPOINT, digest
from scripts.inkling_live_mirror import mirror
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_runner import run_profile


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_natural_quality_runtime import validate_bundle
    from kvt_vllm.inkling_query_likelihood import POLICY, SCOPE, shortlist

    r = Path(config["output"])
    r.mkdir(parents=True, exist_ok=True)
    bundle = read(Path(config["original_bundle"]))
    tok = Tokenizer.from_file(str(Path(config["models"]) / "Mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    jobs = []
    for w in [65536, 131072, 262144]:
        jobs.extend(validate_bundle(bundle, w)[0])
    assert len(jobs) == 6 and sha(Path(config["checkpoint"]) / "index.json") == CHECKPOINT
    prepared = {j["uid"]: shortlist(j, tok) for j in jobs}
    declaration = dict(
        scope=SCOPE,
        policy=POLICY,
        original_plan_sha256=bundle["plan"]["plan_sha256"],
        original_bundle_sha256=sha(Path(config["original_bundle"])),
        shortlists_sha256=digest(prepared),
        uids=sorted(prepared),
        n=6,
        rerank_requests=192,
        new_native_answers=0,
        new_mapped_answers=6,
        new_evidence_answers=6,
        checkpoint_sha256=CHECKPOINT,
        selector_sha256=sha(Path(shortlist.__code__.co_filename)),
        scoring_only_original_question_suffix=True,
        selection_uses_gold=False,
        selection_uses_small_outputs=False,
        temperature=0,
        seed=42,
        answer_cap=128,
        original_router_transfer_n=0,
        forced_intervention=True,
        confirmation_release_authority=False,
        prospective_release_authority=False,
        no_serving_speed_claim=True,
        rerank_engine_startup_reported_separately=True,
    )
    save(r / "original-runtime.json", bundle, exclusive=True)
    save(r / "shortlists.json", prepared, exclusive=True)
    save(r / "predeclaration.json", declaration, exclusive=True)
    save(
        r / "quality-gate.json",
        dict(
            valid=True,
            prequery_declaration_sha256=digest(declaration),
            no_quality_threshold=True,
            confirmation_release_authority=False,
        ),
    )
    return declaration


def freeze_selected(config):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_query_likelihood import POLICY, selection

    r = Path(config["output"])
    original = read(r / "original-runtime.json")
    prepared = read(r / "shortlists.json")
    declaration = read(r / "predeclaration.json")
    done = read(r / "rerank/complete.json")
    assert done["complete"] and done["n"] == 6 and done["actual_rerank_requests"] == 192
    assert digest(prepared) == declaration["shortlists_sha256"]
    tok = Tokenizer.from_file(str(Path(config["models"]) / "Mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    receipts = {}
    freeze = {}
    geometry = {}
    for job in original["plan"]["items"]:
        uid = job["uid"]
        p = r / "rerank" / (digest(uid) + ".json")
        record = read(p)
        assert next(v["sha256"] for v in done["rows"] if v["uid"] == uid) == sha(p)
        actual = selection(job, tok, prepared[uid], record)
        ids = actual["boundary"]["input_ids"]
        control = actual["replay"]["compressed_input_ids"]
        s = actual["selective"]
        assert max(len(ids), len(control)) + 128 <= 8192
        receipts[uid] = record
        freeze[uid] = dict(
            donor=digest(s["donor_input_ids"]),
            receiver=digest(ids),
            control=digest(control),
            spans=actual["memory"]["native_evidence_spans"],
        )
        geometry[uid] = dict(
            actual["query_likelihood"],
            original_tokens=len(job["boundary"]["input_ids"]),
            receiver_tokens=len(ids),
            native_evidence_tokens=actual["memory"]["native_evidence_tokens"],
        )
    bundle = dict(
        natural=original,
        freeze=freeze,
        windows=[65536, 131072, 262144],
        policy=POLICY,
        shortlists=prepared,
        rerank_receipts=receipts,
    )
    save(r / "runtime-only.json", bundle, exclusive=True)
    save(r / "geometry.json", geometry, exclusive=True)
    save(
        r / "selection-complete.json",
        dict(
            complete=True,
            n=6,
            runtime_sha256=digest(bundle),
            declaration_sha256=digest(declaration),
            physical_rerank_complete_sha256=sha(r / "rerank/complete.json"),
            new_small_answers=0,
        ),
        exclusive=True,
    )


def backup(config):
    mirror(Path(config["output"]), Path(config["mirror"]), Path(config["output"]) / "mirror-status.json")


def phase(config, name, args, gpu=False):
    r = Path(config["output"])
    intent = r / (name + "-intent.json")
    if intent.exists():
        raise ValueError("prior phase intent; no automatic repeat")
    save(intent, dict(phase=name, started=time.time(), automatic_retry=False), exclusive=True)
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--ipc=host",
        "--uts=host",
        "--cpus",
        "8",
        "--memory",
        "48g",
        "-e",
        "PYTHONPATH=/code",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "HF_HUB_OFFLINE=1",
    ]
    if gpu:
        command += ["--gpus", '"device=0"']
    else:
        command += ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    for source, target in [
        (config["code"], "/code:ro"),
        (str(r), "/result"),
        (config["models"], "/models:ro"),
        (config["checkpoint"], "/checkpoint:ro"),
        (config["kernel_cache"], "/root/.cache/flashinfer"),
    ]:
        command += ["-v", source + ":" + target]
    command += ["--entrypoint", "python3", config["image"], "-P", *args]
    cid = None
    outcome = dict(status="error")
    try:
        cid = sp.check_output(command, text=True).strip()
        save(r / (name + "-launch.json"), dict(command=command, container_id=cid))
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                if state["ExitCode"] != 0:
                    raise RuntimeError(name + " exited" + str(state["ExitCode"]))
                outcome = dict(status="complete", exit_code=0)
                break
            time.sleep(10)
        else:
            raise TimeoutError("bounded rerank phase")
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (r / (name + ".log")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
        save(r / (name + "-outcome.json"), outcome)
        backup(config)


def wait_priority(config):
    while not all(complete_priority(Path(p)) for p in config["priority_status"]):
        time.sleep(30)
    if time.time() >= config["no_new_phase_after_unix"]:
        raise RuntimeError("overnight priority cutoff reached before phase; no launch")


def run(config):
    r = Path(config["output"])
    with (r / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        assert digest(read(r / "predeclaration.json")) == config["declaration_sha256"]
        save(r / "status.json", dict(stage="waiting_primary_speed_priority", model_queries=0))
        backup(config)
        wait_priority(config)
        with acquire(config, r):
            wait_priority(config)
            save(r / "status.json", dict(stage="running_actual_mini_rerank"))
            phase(
                config,
                "rerank",
                [
                    "-m",
                    "kvt_vllm.inkling_query_likelihood",
                    "--inputs",
                    "/result/original-runtime.json",
                    "--shortlists",
                    "/result/shortlists.json",
                    "--model",
                    "/models/Mini",
                    "--output",
                    "/result/rerank",
                ],
                gpu=True,
            )
        phase(
            config,
            "freeze-selection",
            ["-m", "scripts.inkling_query_likelihood_run", "freeze", "--config", "/result/container-config.json"],
        )
        bundle = read(r / "runtime-only.json")
        for window in [65536, 131072, 262144]:
            wait_priority(config)
            jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == window]
            cfg = dict(
                config,
                inputs=str(r / "runtime-only.json"),
                backend_module="kvt_vllm.inkling_query_likelihood_runtime",
                separate_profile_stores=True,
                panel_intent=dict(
                    planned_prompt_ids=[j["uid"] for j in jobs],
                    planned_native_controls=2,
                    planned_selective_requests=2,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=2,
                    bounded_donor_forwards=2,
                    planned_candidate_arm="query-likelihood-forced",
                    max_donor_tokens=1024,
                    planned_answer_requests=4,
                    planned_timing_requests=0,
                ),
            )
            with acquire(config, r):
                wait_priority(config)
                save(r / "status.json", dict(stage="running_mapped_and_control", window=window))
                run_profile(
                    cfg,
                    dict(
                        length=window, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192
                    ),
                    r,
                )
            assert read(r / "profiles" / str(window) / "outcome.json")["status"] == "complete"
            backup(config)
        save(
            r / "complete.json",
            dict(
                complete=True,
                n=6,
                answers=12,
                rerank_requests=192,
                unique_originals=6,
                native_answer_requests=0,
                original_plan_sha256=bundle["natural"]["plan"]["plan_sha256"],
                runtime_sha256=digest(bundle),
                confirmation_release_authority=False,
            ),
            exclusive=True,
        )
        save(r / "status.json", dict(stage="complete_model_archive_pending"))
        backup(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "freeze", "run"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        print(
            json.dumps(prepare(c) if a.mode == "prepare" else freeze_selected(c) if a.mode == "freeze" else run(c)),
            flush=True,
        )
    except BaseException as e:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
