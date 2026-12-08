"""Warmup once and time nine requests with original cold prompt caches and a pinned QA record."""

import argparse
import fcntl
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


LONG_IMPLEMENTATION = "acb9d9275f343f94a8ff850e6ca802d29a810f0870f9d69ab42254dd5f7c7b0e"
LONG_ORDER = [[0, 1, 2, 3, 4, 5], [3, 2, 5, 4, 1, 0], [4, 5, 0, 1, 2, 3]]


def physical_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def long_inputs(root, parent):
    from scripts.inkling_linked_screen import FOLLOWUP_SHA, digest, jobs, verify_followup

    receipts, scores, freeze = {}, {}, {}
    plan = None
    for window in (131072, 262144):
        source = parent / str(window)
        receipt = json.loads((source / "verified.json").read_text())
        if not receipt.get("readback_verified") or not receipt.get("quality_complete"):
            raise ValueError("cold linked quality/publication incomplete")
        for name, expected in receipt["files"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or physical_sha(source / path) != expected:
                raise ValueError("cold linked evidence changed")
        required = {
            "runtime-only.json",
            "quality/summary.json",
            "quality/paired.jsonl",
            "long6-freeze.json",
            f"profiles/{window}/measurements/deployment.json",
        }
        if not required <= set(receipt["files"]):
            raise ValueError("cold receipt missing runtime/quality/deployment pins")
        bundle = json.loads((source / "runtime-only.json").read_text())
        verify_followup(source, bundle, window)
        jobs(bundle["plan"], window)
        deployment = json.loads((source / f"profiles/{window}/measurements/deployment.json").read_text())
        if deployment["implementation_sha256"] != LONG_IMPLEMENTATION:
            raise ValueError("cold source implementation differs")
        if plan is not None and plan != bundle["plan"]:
            raise ValueError("two cold windows have different original plans")
        plan = bundle["plan"]
        if set(freeze).intersection(bundle["freeze"]):
            raise ValueError("cold windows repeat a UID")
        freeze.update(bundle["freeze"])
        receipts[str(window)] = physical_sha(source / "verified.json")
        scores[str(window)] = json.loads((source / "quality/summary.json").read_text())
        target = root / "prior-quality" / str(window)
        target.mkdir(parents=True, exist_ok=True)
        for name in ("verified.json", "quality/summary.json", "quality/paired.jsonl", "long6-freeze.json"):
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and physical_sha(dest) != physical_sha(source / name):
                raise ValueError("saved prior-quality evidence differs")
            if not dest.exists():
                shutil.copy2(source / name, dest)
    if len(freeze) != 6 or physical_sha(parent / "long6-freeze.json") != FOLLOWUP_SHA:
        raise ValueError("wrong six-question shape freeze")
    bundle = dict(plan=plan, freeze=freeze, windows=[131072, 262144])
    inputs = root / "runtime-only.json"
    if inputs.exists() and json.loads(inputs.read_text()) != bundle:
        raise ValueError("previous warmed inputs differ")
    save(inputs, bundle)
    save(
        root / "quality-gate.json",
        dict(
            valid=True,
            prior_quality_receipts=receipts,
            prior_cold_scores=scores,
            runtime_file_sha256=physical_sha(inputs),
            implementation_sha256=LONG_IMPLEMENTATION,
            shape_freeze_sha256=FOLLOWUP_SHA,
            freeze_sha256=digest(freeze),
            order=LONG_ORDER,
            public_prompts=6,
            independent_repeats=3,
            new_quality_queries=0,
            one_synthetic_warmup_tokens=65000,
            original_cpu_dispatch_charged=True,
            fresh_source_and_target_forwards=True,
            original_zero_start_promotion_unchanged=True,
            confirmation_release_authority=False,
        ),
    )
    return receipts


def check_source_copy(root):
    ledger = json.loads((root / "source-copy.json").read_text())
    for name, expected in ledger["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or physical_sha(root / "code" / path) != expected:
            raise ValueError("copied cold implementation changed")
    for name, expected in ledger["warm_overlay"].items():
        if physical_sha(root / "code" / name) != expected:
            raise ValueError("warm measurement overlay changed")


def run_long(root, parent, priorities):
    with (root / "supervisor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_source_copy(root)
        save(root / "status.json", dict(stage="waiting_for_both_cold_windows_and_quality_priority"))
        deadline = time.monotonic() + 172800
        while True:
            ready = all((parent / str(w) / "verified.json").exists() for w in (131072, 262144))
            for path in priorities:
                ready &= path.exists() and json.loads(path.read_text()).get("stage") in {
                    "complete",
                    "failed",
                    "error",
                    "complete_gpu_released",
                    "model_work_complete_gpu_released",
                }
            if ready:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("bounded warm long6 queue expired")
            time.sleep(20)
        receipts = long_inputs(root, parent)
        cfg = json.loads((parent / "262144/config.json").read_text())
        cfg.update(
            output=str(root),
            code=str(root / "code"),
            inputs=str(root / "runtime-only.json"),
            shared_directory="/dev/shm/inkling-linked-warmed-long6",
            mini_port=18842,
            small_port=18843,
            backend_module="kvt_vllm.inkling_linked_warm",
            separate_profile_stores=True,
            profiles=[
                dict(length=262144, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192)
            ],
            panel_intent=dict(
                planned_native_controls=0,
                planned_selective_requests=19,
                bounded_donor_forwards=19,
                additional_native_head_captures=19,
                max_donor_tokens=1024,
                new_answer_requests=0,
                independent_questions=6,
                warmups=1,
                planned_candidate_arm="warm-replica-cold-prompt-linked-long6",
            ),
        )
        save(root / "config.json", cfg)
        save(root / "status.json", dict(stage="waiting_shared_lease"))
        with acquire(cfg, root):
            check_source_copy(root)
            save(root / "status.json", dict(stage="running19_finite_first_token_requests"))
            started = time.time()
            run_profile(cfg, cfg["profiles"][0], root)
        profile = root / "profiles/262144"
        outcome = json.loads((profile / "outcome.json").read_text())
        if outcome["status"] != "complete":
            raise RuntimeError(outcome)
        data = profile / "measurements"
        result = json.loads((data / "summary.json").read_text())
        if not (
            result["complete"]
            and len(result["records"]) == 19
            and result["measured_requests"] == 18
            and result["order"] == LONG_ORDER
        ):
            raise ValueError("incomplete finite warm long6 protocol")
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
        save(root / "status.json", dict(stage="model_work_complete_gpu_released"))
        archive = root / "raw.tgz"
        with tarfile.open(archive, "x:gz") as output:
            for path in sorted(root.rglob("*")):
                if (
                    path.is_file()
                    and not path.is_relative_to(root / "code")
                    and path.suffix in {".json", ".jsonl", ".log"}
                ):
                    output.add(path, arcname=path.relative_to(root))
        remote = cfg["archive"].split("/development-diagnostics/")[0] + "/latency/linked-warmed-long6/raw.tgz"
        checksum = physical_sha(archive)
        subprocess.run(["rclone", "copyto", "--immutable", str(archive), remote], check=True)
        with subprocess.Popen(["rclone", "cat", remote], stdout=subprocess.PIPE) as process:
            h = hashlib.sha256()
            for block in iter(lambda: process.stdout.read(2**20), b""):
                h.update(block)
            if process.wait() or h.hexdigest() != checksum:
                raise ValueError("warm long6 R2 readback differs")
        save(
            root / "verified.json",
            dict(
                raw_archive=remote,
                sha256=checksum,
                complete=True,
                readback_verified=True,
                summary=result,
                prior_quality_receipts=receipts,
                implementation_sha256=LONG_IMPLEMENTATION,
                files={
                    str(p.relative_to(root)): physical_sha(p)
                    for p in root.rglob("*.json")
                    if not p.is_relative_to(root / "code") and p.name not in {"verified.json", "status.json"}
                },
            ),
        )
        subprocess.run(
            [
                "rclone",
                "copyto",
                "--immutable",
                str(root / "verified.json"),
                remote.rsplit("/", 1)[0] + "/verified.json",
            ],
            check=True,
        )
        save(root / "status.json", dict(stage="complete", r2_readback_sha256=checksum))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--long6", action="store_true")
    p.add_argument("--priority-status", type=Path, action="append", default=[])
    a = p.parse_args()
    try:
        if a.long6:
            run_long(a.root, a.parent, a.priority_status)
        else:
            run(a.root, a.parent)
    except BaseException as e:
        save(a.root / "status.json", dict(stage="failed", error=repr(e)))
        raise
