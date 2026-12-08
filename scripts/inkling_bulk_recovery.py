"""Finite13/6GiB bulk-panel recovery; preserve the zero-request startup failure."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, save
from scripts.inkling_selective_timing_runner import run_profile, sha

GIB = 1024**3
SPEC = dict(length=32768, receiver_max_model_len=32769, small_kv_bytes=13 * GIB, mini_kv_bytes=6 * GIB)
FROZEN = "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"


def read(path):
    return json.loads(Path(path).read_text())


def capacity_audit(failed, predecessor):
    failed, predecessor = Path(failed), Path(predecessor)
    failure = read(failed / "profiles/32768/outcome.json")
    old = read(failed / "config.json")
    good = read(predecessor / "config.json")
    profile = predecessor / "profiles/32768"
    prior = read(profile / "outcome.json")
    if failure["status"] != "error" or not failure.get("all_primary_gpus_idle_after_cleanup"):
        raise ValueError("failure must be terminal with owned containers cleaned")
    bad = failed / "profiles/32768"
    if (
        (bad / "measurement-launch.json").exists()
        or any((bad / "measurements").glob("*.json"))
        or (bad / "mini-launch.json").exists()
    ):
        raise ValueError("not a zero-request Small startup failure; no automatic repeat")
    log = (bad / "small.log").read_text()
    if not re.search(r"max seq len \(32769\).*12\.32 GiB KV cache is needed.*\(6\.0 GiB\)", log):
        raise ValueError("different failure mechanism")
    if prior["status"] != "complete" or prior["summary"]["complete_pairs"] != 64:
        raise ValueError("matching predecessor did not complete64 pairs")
    if prior["profile"] != dict(length=32768, small_kv_bytes=13 * GIB, mini_kv_bytes=6 * GIB):
        raise ValueError("predecessor used different native capacity")
    for key in ("image", "revisions", "models", "checkpoint", "small_memory_utilization", "mini_memory_utilization"):
        if old[key] != good[key]:
            raise ValueError("predecessor deployment differs: " + key)
    roles = {}
    for role, tp, maximum, chunk, kv in [("small", 8, 32769, 8192, 13 * GIB), ("mini", 4, 2049, 2048, 6 * GIB)]:
        ready = read(profile / (role + "-ready.json"))
        settings = ready["settings"]
        expected = dict(
            tensor_parallel_size=tp,
            max_model_len=maximum,
            max_num_batched_tokens=chunk,
            kv_cache_memory_bytes=kv,
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_seqs=1,
        )
        if any(settings.get(k) != v for k, v in expected.items()):
            raise ValueError("actual predecessor native settings differ: " + role)
        if settings["revision"] != old["revisions"][role]:
            raise ValueError("model revision differs")
        text = (profile / (role + ".log")).read_text()
        match = re.search(
            r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text
        )
        if not match:
            raise ValueError("missing measured native capacity")
        tokens, request = map(lambda s: int(s.replace(",", "")), match.group(1, 2))
        if request != maximum or tokens < maximum:
            raise ValueError("insufficient actual capacity")
        weights = re.search(r"Model loading took ([\d.]+) GiB memory", text)
        free = re.search(r"Initial free memory ([\d.]+) GiB", text)
        if not weights or not free:
            raise ValueError("missing actual placement memory")
        roles[role] = dict(
            settings=expected,
            cache_capacity_tokens=tokens,
            maximum_concurrency=float(match.group(3)),
            loaded_model_gib=float(weights.group(1)),
            initial_free_gib=float(free.group(1)),
        )
    evidence = {}
    for prefix, directory in [("failure", failed), ("matched_predecessor", predecessor)]:
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".log") and "code" not in path.relative_to(directory).parts:
                evidence[prefix + "/" + str(path.relative_to(directory))] = sha(path)
    return dict(
        valid=True,
        zero_failed_bulk_requests=True,
        corrected_spec=SPEC,
        roles=roles,
        small_required_gib_reported=12.32,
        small_allocated_gib=13,
        mini_actual_input_limit=2048,
        mini_engine_limit=2049,
        shared_rank_estimated_remaining_gib=roles["mini"]["initial_free_gib"] - roles["mini"]["loaded_model_gib"] - 6,
        memory_estimate_limit="remaining estimate excludes extra Mini workspaces; actual complete64 predecessor proves colocated fit",
        eager_control=True,
        compiled_native_claim=False,
        prior_successful_pairs_repeated=False,
        evidence_sha256=evidence,
    )


def donor_finished(root):
    root = Path(root)
    outcome = root / "donor-outcome.json"
    if not outcome.exists():
        return False
    if read(outcome)["exit_code"] != 0:
        raise ValueError("rank16 donor failed; retention recovery keeps priority")
    capture = read(root / "results/mini/capture.json")
    if (
        capture.get("complete") is not True
        or len(capture["records"]) != 30
        or capture.get("plan_sha256") != "9c3f36bd231d6695d8849689cbf825e104444a8bcfe58bc1e92187d28ccf0b51"
    ):
        raise ValueError("rank16 donor outcome lacks complete30 real captures")
    return True


def priorities_ready(config):
    if not donor_finished(config["rank16_root"]):
        return False
    for gate in config["priority_gates"]:
        path = Path(gate["path"])
        if not path.exists():
            return False
        if read(path).get("stage") not in gate["allowed_stages"]:
            return False
    return True


def publish(config, root):
    archive = root / "paired-panel.tar.gz"
    if not archive.exists():
        with tarfile.open(archive.with_suffix(".partial"), "w:gz") as tf:
            for p in sorted(root.rglob("*")):
                if p.is_file() and not p.is_relative_to(root / "code") and p.suffix in (".json", ".jsonl", ".log"):
                    tf.add(p, arcname=str(p.relative_to(root)))
        archive.with_suffix(".partial").rename(archive)
    target = config["archive"].rstrip("/")
    sp.run(["rclone", "copyto", "--immutable", str(archive), target + "/paired-panel.tar.gz"], check=True)
    with sp.Popen(["rclone", "cat", target + "/paired-panel.tar.gz"], stdout=sp.PIPE) as proc:
        h = hashlib.sha256()
        for block in iter(lambda: proc.stdout.read(2**20), b""):
            h.update(block)
        if proc.wait() != 0 or h.hexdigest() != sha(archive):
            raise ValueError("R2 archive readback differs")
    save(
        root / "verified.json",
        dict(
            readback_verified=True,
            archive=target + "/paired-panel.tar.gz",
            sha256=sha(archive),
            source_revision=config["source_revision"],
            capacity_audit_sha256=sha(root / "capacity-audit.json"),
        ),
    )
    sp.run(["rclone", "copyto", "--immutable", str(root / "verified.json"), target + "/verified.json"], check=True)


def main(config):
    root = Path(config["output"])
    failed = Path(config["failed_root"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = capacity_audit(failed, config["matched_predecessor"])
        save(root / "capacity-audit.json", audit)
        for name, expected in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != expected:
                raise ValueError("frozen failed backend source differs")
        # The entire original runtime bundle, route and immutable inputs are reused.
        if sha(Path(config["inputs"])) != sha(Path(read(failed / "config.json")["inputs"])):
            raise ValueError("recovery input bytes differ")
        bundle = read(config["inputs"])
        frozen = json.loads(bundle["frozen_file"])
        if hashlib.sha256(bundle["frozen_file"].encode()).hexdigest() != FROZEN:
            raise ValueError("frozen dispatch differs")
        ids = list(frozen["routes"])
        if len(ids) != 64 or sum(r["route"] == "transfer" for r in frozen["routes"].values()) != 22:
            raise ValueError("wrong64 panel/22 routes")
        gate = read(failed / "quality-gate.json")
        if not gate["valid"] or gate["frozen_policy_sha256"] != FROZEN:
            raise ValueError("failed predecessor quality binding differs")
        quality = Path(config["quality"])
        if (
            sha(quality / "verified.json") != gate["quality_verified_sha256"]
            or sha(quality / "paired.jsonl") != gate["paired_sha256"]
        ):
            raise ValueError("original scored quality receipt changed")
        save(
            root / "quality-gate.json",
            {
                **gate,
                "capacity_recovery_audit_sha256": sha(root / "capacity-audit.json"),
                "original_failure_immutable": str(failed),
            },
        )
        lineage = root / "predecessor-evidence"
        for label, source in [("failure", failed), ("matched_predecessor", Path(config["matched_predecessor"]))]:
            for path in source.rglob("*"):
                if path.is_file() and path.suffix in (".json", ".log") and "code" not in path.relative_to(source).parts:
                    target = lineage / label / path.relative_to(source)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        save(
            root / "status.json",
            dict(
                stage="waiting_rank16_donor_and_existing_quality_priorities",
                model_requests=0,
                original_natural_wait_target_unchanged=True,
            ),
        )
        while True:
            while not priorities_ready(config):
                time.sleep(30)
            lease = Path(config["gpu_lock"]).open("a")
            fcntl.flock(lease, fcntl.LOCK_EX)
            if gpu_idle() and priorities_ready(config):
                break
            lease.close()
            time.sleep(15)
        config["panel_intent"] = dict(
            planned_prompt_ids=ids,
            planned_native_controls=64,
            planned_selective_requests=22,
            planned_native_fallback_requests=42,
            additional_native_head_captures=22,
            bounded_donor_forwards=22,
            planned_candidate_arm="lexical-concentration",
            failed_predecessor_requests=0,
            original_natural_wait_target_unchanged=True,
            automatic_retries=False,
        )
        with lease:
            save(
                root / "status.json",
                dict(stage="running_corrected_bulk64", small_kv_bytes=13 * GIB, mini_kv_bytes=6 * GIB),
            )
            run_profile(config, SPEC, root)
        outcome = read(root / "profiles/32768/outcome.json")
        ok = outcome["status"] == "complete" and outcome["summary"]["complete_pairs"] == 64
        save(root / "status.json", dict(stage="gpu_released_publishing", model_work_complete=ok))
        publish(config, root)
        save(
            root / "status.json",
            dict(
                stage="complete" if ok else "failed",
                readback_verified=True,
                repeated_failed_bulk_requests=0,
                original_predecessor_untouched=True,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        main(c)
    except BaseException as error:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        raise
