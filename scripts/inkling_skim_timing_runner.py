"""Detached early12 timing after actual paired long4 and predecessor terminal.

Reuses the existing full-input-capacity profile runner without changing its
GPU placement, timeout, cleanup, lease or no-retry behavior.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, run_profile, save

PLAN_SHA = "adcf1e6b1120e29bc95fb7021d41f3ae0cdd531bb7c0bc9a32324be0f1ecf833"
CHECKPOINT_SHA = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(root, checkpoint, output):
    from kvt_vllm import inkling_map as mapping
    from kvt_vllm.inkling_selective_donor import validate_job
    from kvt_vllm.inkling_skim_donor import POLICY, source_cost_receipt
    from kvt_vllm.inkling_transfer import digest, verify_ranks
    from scripts.inkling_score_candidate import export_records

    plan = json.loads((root / "plan.json").read_text())
    if plan["plan_sha256"] != PLAN_SHA or len(plan["items"]) != 4 or sha(checkpoint / "index.json") != CHECKPOINT_SHA:
        raise ValueError("selective long4 plan/checkpoint changed")
    capture = json.loads((root / "mini/capture.json").read_text())
    mapped = json.loads((root / "mapping.json").read_text())
    adapter = digest([POLICY, CHECKPOINT_SHA])
    if (
        not capture["complete"]
        or capture["plan_sha256"] != PLAN_SHA
        or mapped["plan_sha256"] != PLAN_SHA
        or mapped["mapper_digest"] != adapter
    ):
        raise ValueError("incomplete or wrong source/mapping")
    ids = {j["uid"] for j in plan["items"]}
    if set(capture["records"]) != ids or set(mapped["items"]) != ids:
        raise ValueError("wrong captured/mapped case set")
    records, scores, sources = {}, {}, {}
    for arm in ["mapped_replay", "evidence_only"]:
        records[arm] = {
            j["uid"]: json.loads((root / "replay-responses" / arm / (digest(j["uid"]) + ".json")).read_text())
            for j in plan["items"]
        }
        rows = export_records(plan, records[arm], arm)
        if any(r["score"] is None or r["score_status"] != "scored" for r in rows):
            raise ValueError("long4 quality incomplete; no score threshold is applied")
        scores[arm] = dict(n=4, mean_score=sum(r["score"] for r in rows) / 4, rows=rows)
    for job in plan["items"]:
        validate_job(job)
        uid = job["uid"]
        entry, source = mapped["items"][uid], capture["records"][uid]
        translation = entry["translation"]
        costs = source_cost_receipt(job, source, POLICY)
        if any(translation.get(key) != value for key, value in costs.items()):
            raise ValueError("actual skim/full-depth work missing from physical mapping receipt")
        if (
            source["input_ids"] != job["selective"]["donor_input_ids"]
            or not source["request_id"]
            or source != entry["donor_capture"]
        ):
            raise ValueError("actual bounded source receipt mismatch")
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        target_identity = translation["target_identity"]
        if (
            target_identity["world"] != 8
            or translation["mapper_sha256"] != adapter
            or translation["selective"] != job["selective"]
        ):
            raise ValueError("wrong target mapper or selective policy")
        source_ranks = verify_ranks(
            root / "mini",
            source["artifact"],
            translation["source_identity"],
            len(source["input_ids"]),
            digest(source["input_ids"]),
            translation["source_identity"]["world"],
        )
        target_ranks = verify_ranks(root / "small", entry["artifact"], target_identity, len(prefix), digest(prefix), 8)
        mapping.read_envelopes(root / "small", entry["artifact"], target_identity, prefix)
        actual = records["mapped_replay"][uid]
        loads = actual["load_receipts"]
        if (
            actual["mapping_receipt"] != entry
            or actual["actual_input_ids"] != job["boundary"]["input_ids"]
            or records["evidence_only"][uid]["actual_input_ids"] != job["replay"]["compressed_input_ids"]
        ):
            raise ValueError("actual generation does not bind exact mapped/control inputs")
        if sorted(r["rank"] for r in loads) != list(range(8)):
            raise ValueError("missing actual target rank loads")
        for receipt in loads:
            if (
                receipt["rank_sha256"] != target_ranks[receipt["rank"]]["sha256"]
                or receipt["prefix_sha256"] != digest(prefix)
                or receipt["prefix_length"] != len(prefix)
                or not receipt["prefill_complete"]
            ):
                raise ValueError("physical target load proof mismatch")
        sources[uid] = dict(
            source_rank_sha256=[r["sha256"] for r in source_ranks],
            target_rank_sha256=[r["sha256"] for r in target_ranks],
            actual_bounded_full_depth_tokens=len(source["input_ids"]),
            actual_original_skim_tokens=source["skim"]["input_tokens"],
        )
    save(
        output,
        dict(
            valid=True,
            plan_sha256=PLAN_SHA,
            checkpoint_sha256=CHECKPOINT_SHA,
            physical_artifacts=sources,
            quality=scores,
            score_threshold_applied=False,
            confirmation_released=False,
            new_model_requests=0,
            input_file_sha256={
                str(p.relative_to(root)): sha(p)
                for p in [
                    root / "plan.json",
                    root / "mapping.json",
                    root / "mini/capture.json",
                    *sorted((root / "replay-responses").glob("*/*.json")),
                ]
            },
        ),
    )


def check_saved_gate(config, root):
    gate = json.loads((root / "quality-gate.json").read_text())
    if (
        gate.get("valid") is not True
        or gate.get("plan_sha256") != PLAN_SHA
        or gate.get("checkpoint_sha256") != CHECKPOINT_SHA
        or gate.get("score_threshold_applied") is not False
    ):
        raise ValueError("saved quality gate is foreign or invalid")
    if sha(Path(config["checkpoint"]) / "index.json") != CHECKPOINT_SHA:
        raise ValueError("checkpoint changed since quality audit")
    for relative, expected in gate["input_file_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or sha(Path(config["quality_results"]) / path) != expected:
            raise ValueError("quality evidence changed since audit")


def prerequisites(config):
    state = Path(config["quality_status"])
    if not state.exists() or json.loads(state.read_text()).get("stage") != "complete_gpu_released":
        return "waiting_for_actual_skim4_mapped_and_control_outputs"
    terminal = Path(config["predecessor_outcome"])
    if not terminal.exists() or json.loads(terminal.read_text()).get("status") not in {
        "complete",
        "error",
        "interrupted_previous_attempt",
    }:
        return "waiting_for_existing_fast32k_terminal"
    if sha(terminal) != config["predecessor_outcome_sha256"]:
        raise ValueError("pinned predecessor terminal changed")
    return None


def publish_results(config, root):
    from scripts.inkling_selective_timing_publish import export, publish

    target = root / "publication"
    if not export(root, target):
        raise ValueError("completed timing not exportable")
    receipt = json.loads((target / "complete.json").read_text())
    receipt["scope"] = "three matched original32K native/early12-plus-bounded2048 pairs; both source forwards charged"
    receipt["candidate_policy"] = "early12-wide-selective-complement-v1"
    save(target / "complete.json", receipt)
    publish(dict(cache=str(target), r2=config["r2"], make_comparison=False), pull=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--publish-only", action="store_true")
    p.add_argument("--audit", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.audit:
        audit(a.audit, a.checkpoint, a.output)
        return
    c = json.loads(a.config.read_text())
    root = Path(c["output"])
    root.mkdir(parents=True, exist_ok=True)
    if a.publish_only:
        publish_results(c, root)
        return
    _required = dict(
        backend_module="kvt_vllm.inkling_skim_timing",
        profile_timeout_seconds=1800,
        shared_directory="/dev/shm/inkling-skim12-timing",
    )
    if any(c.get(k) != v for k, v in _required.items()):
        raise ValueError("unexpected skim timing serving safeguards")
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            reason = prerequisites(c)
            if reason is None:
                break
            save(root / "status.json", dict(stage=reason, pid=os.getpid(), model_requests_started=0))
            time.sleep(30)
        if not (root / "quality-gate.json").exists():
            command = [
                "sudo",
                "-n",
                "docker",
                "run",
                "--rm",
                "--cpus",
                "4",
                "--memory",
                "16g",
                "-v",
                c["code"] + ":/work:ro",
                "-v",
                c["quality_results"] + ":/quality:ro",
                "-v",
                c["checkpoint"] + ":/checkpoint:ro",
                "-v",
                str(root) + ":/result",
                "-e",
                "PYTHONPATH=/work",
                "-e",
                "OMP_NUM_THREADS=4",
                "-w",
                "/work",
                "--entrypoint",
                "python3",
                c["image"],
                "-m",
                "scripts.inkling_skim_timing_runner",
                "--audit",
                "/quality",
                "--checkpoint",
                "/checkpoint",
                "--output",
                "/result/quality-gate.json",
            ]
            with (root / "quality-audit.log").open("a") as log:
                sp.run(command, stdout=log, stderr=sp.STDOUT, check=True)
        profiles = root / "profiles"
        profiles.mkdir(exist_ok=True)
        save(
            root / "authorized-request-budget.json",
            dict(
                native_original_controls=3,
                original12_visit_skims=3,
                bounded48_visit_donors=3,
                native_opening_requests=3,
                mapped_receiver_requests=3,
                batch_size=1,
                original_context_tokens=32768,
                source_total_forward_tokens_per_candidate=34816,
                source_total_is_maximum=True,
                no_automatic_retry=True,
            ),
        )
        while True:
            with Path(c["gpu_lock"]).open("a") as lease:
                save(root / "status.json", dict(stage="waiting_for_exclusive_gpu_lease", pid=os.getpid()))
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(10)
                    continue
                if prerequisites(c) is None and gpu_idle():
                    check_saved_gate(c, root)
                    save(root / "status.json", dict(stage="running", pid=os.getpid()))
                    run_profile(c, dict(length=32768, mini_kv_bytes=6442450944, small_kv_bytes=6442450944), profiles)
                    break
            time.sleep(30)
        outcome = json.loads((profiles / "32768/outcome.json").read_text())
        save(
            root / "status.json",
            dict(
                stage="terminal",
                outcome_status=outcome["status"],
                pid=os.getpid(),
                gpu_lease_released=True,
                all_gpus_idle=gpu_idle(),
            ),
        )
        publish_results(c, root)


if __name__ == "__main__":
    main()
