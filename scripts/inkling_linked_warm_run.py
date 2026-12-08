"""Warmup once and time nine requests with original cold prompt caches and a pinned QA record."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import save
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_runner import run_profile

PREVIOUS = "cb97528ad11a43d6e550c7851205bbd7e881aef66a036aae25e2b3a63d7d71a9"


def run(root, parent):
    raw = (parent / "verified.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PREVIOUS or not json.loads(raw)["quality_complete"]:
        raise ValueError("wrong original scored linked service")
    cfg = json.loads((parent / "config.json").read_text())
    inputs = root / "runtime-only.json"
    shutil.copyfile(parent / "runtime-only.json", inputs)
    gate = json.loads((parent / "quality-gate.json").read_text())
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != gate["runtime_file_sha256"]:
        raise ValueError("input file changed")
    save(
        root / "quality-gate.json",
        dict(
            valid=True,
            previous_receipt_sha256=PREVIOUS,
            runtime_file_sha256=gate["runtime_file_sha256"],
            previous_scores=json.loads((parent / "quality/summary.json").read_text())["mean_score"],
            protocol="One synthetic 65000-token warmup per service then nine cache-cold requests in Latin-square order. Startup and warmup charged separately.",
            fresh_source_and_target_forwards=True,
            public_prompts=3,
            independent_repeats=3,
            new_quality_queries=0,
        ),
    )
    cfg.update(
        output=str(root),
        code=str(root / "code"),
        inputs=str(inputs),
        shared_directory="/dev/shm/inkling-warmed-linked",
        mini_port=18830,
        small_port=18831,
        backend_module="kvt_vllm.inkling_linked_warm",
        separate_profile_stores=True,
        panel_intent=dict(
            planned_native_controls=0,
            planned_selective_requests=10,
            bounded_donor_forwards=10,
            planned_prompt_ids=["one nonbenchmark synthetic"]
            + [j["uid"] for j in json.loads(inputs.read_text())["plan"]["items"] if j["declared_window"] == 65536],
            max_donor_tokens=1024,
            additional_native_head_captures=10,
            planned_candidate_arm="warm-replica-cold-prompt",
            new_answer_requests=0,
        ),
    )
    save(root / "config.json", cfg)
    save(root / "status.json", dict(stage="waiting_shared_lease"))
    with acquire(cfg, root):
        save(root / "status.json", dict(stage="running"))
        started = time.time()
        run_profile(cfg, cfg["profiles"][0], root)
    profile = root / "profiles/65536"
    outcome = json.loads((profile / "outcome.json").read_text())
    if outcome["status"] != "complete":
        raise RuntimeError(outcome)
    data = profile / "measurements"
    result = json.loads((data / "summary.json").read_text())
    if not (result["complete"] and len(result["records"]) == 10 and result["measured_requests"] == 9):
        raise ValueError("incomplete warm profile")
    # The first receipt records the service as ready before the synthetic
    # request. Includes model/worker startup, client init and selector setup.
    first = json.loads((data / "warmup.json").read_text())
    save(
        root / "startup.json",
        dict(
            profile_start_unix=started,
            first_request_start_ns=first["started_ns"],
            profile_start_to_warmup_seconds=first["started_ns"] / 1e9 - started,
            warmup_ttft_ms=result["warmup_ms"],
        ),
    )
    archive = root / "raw.tgz"
    with tarfile.open(archive, "x:gz") as output:
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.is_relative_to(root / "code") and p.suffix in {".json", ".jsonl", ".log"}:
                output.add(p, arcname=str(p.relative_to(root)))
    remote = cfg["archive"].split("/development-diagnostics/")[0] + "/latency/linked-warmed64k/raw.tgz"
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    subprocess.run(["rclone", "copyto", "--immutable", str(archive), remote], check=True)
    checked = subprocess.check_output(["rclone", "cat", remote])
    if hashlib.sha256(checked).hexdigest() != sha:
        raise ValueError("warm archive readback failed")
    save(root / "verified.json", dict(raw_archive=remote, sha256=sha, complete=True, summary=result, prior_qa=PREVIOUS))
    subprocess.run(
        ["rclone", "copyto", "--immutable", str(root / "verified.json"), remote.rsplit("/", 1)[0] + "/verified.json"],
        check=True,
    )
    save(root / "status.json", dict(stage="complete", r2_readback_sha256=sha))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--parent", required=True, type=Path)
    a = p.parse_args()
    try:
        run(a.root, a.parent)
    except BaseException as e:
        save(a.root / "status.json", dict(stage="failed", error=repr(e)))
        raise
