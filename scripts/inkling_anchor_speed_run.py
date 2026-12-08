"""Independent primary anchor long cells and full64 cold service timing; no sealed IO."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_anchor_speed_verify import REGISTRATION, freeze, read, sha
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_linked_screen import baseline_records, copy_baseline
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_long_quality_stock import run as stock_run
from scripts.inkling_selective_timing_runner import run_profile

ORIGINAL = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"


def extract_reference(reference, output):
    """Extract only pinned regular members; never trust archive paths or links."""
    receipt = read(reference / "raw-evidence/verified.json")
    archive = reference / "raw-evidence/evidence.tar.gz"
    if not receipt["readback_verified"] or sha(archive) != receipt["sha256"]:
        raise ValueError("unverified raw reference archive")
    wanted = read(reference / "source-hashes.json")
    with tarfile.open(archive) as stream:
        entries = stream.getmembers()
        if len({m.name for m in entries}) != len(entries):
            raise ValueError("duplicate reference archive member")
        indexed = {m.name: m for m in entries}
        for name, expected in wanted.items():
            p = Path(name)
            entry = indexed[name]
            if p.is_absolute() or ".." in p.parts or not entry.isfile() or receipt["files"][name] != expected:
                raise ValueError("unsafe or unpinned reference member")
            data = stream.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("reference member differs")
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_anchors as selector
    from scripts.inkling_confirmation_lexical import FROZEN
    from scripts.inkling_quality import digest
    from scripts.inkling_score_candidate import plan_digest

    root = Path(config["output"])
    tok = Tokenizer.from_file(config["models"] + "/Mini/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    plan = read(root / "long-original.json")["plan"]
    native = read(root / "native-original.json")
    router_file = root / "router.json"
    if (
        native["plan_sha256"] != ORIGINAL
        or plan_digest({k: v for k, v in native.items() if k != "plan_sha256"}) != ORIGINAL
        or sha(router_file) != FROZEN
    ):
        raise ValueError("original native64/router changed")
    for window in (131072, 262144):
        out = root / str(window)
        out.mkdir(exist_ok=True)
        bundle = freeze(plan, tok, window)
        save_frozen(out / "runtime-only.json", bundle)
        reference = root / "references" / str(window)
        extract_reference(reference, out / "reference-extracted")
        pin = sha(reference / "verified.json")
        copy_baseline(reference, out / "reference-extracted", out / "baseline", pin)
        baseline_records(out / "baseline", plan, window, pin)
        preflight(config, out, selector, native_quality_receipt_sha256=pin)
    out = root / "service64"
    out.mkdir(exist_ok=True)
    frozen = read(router_file)
    selected = {u for u, r in frozen["routes"].items() if r["route"] == "transfer"}
    if len(selected) != 22:
        raise ValueError("original dispatch differs")
    selections = {}
    for job in native["items"]:
        if job["uid"] in selected:
            j = selector.select(job, tok)
            selections[j["uid"]] = dict(
                donor=digest(j["selective"]["donor_input_ids"]),
                receiver=digest(j["boundary"]["input_ids"]),
                spans=j["memory"]["native_evidence_spans"],
            )
    runtime = {k: copy.deepcopy(v) for k, v in native.items() if k not in ("quality", "plan_sha256")}
    runtime.update(kind="matched-latency", source_plan_sha256=ORIGINAL, reference_data_excluded=True)
    runtime["plan_sha256"] = plan_digest(runtime)
    save_frozen(
        out / "runtime-only.json",
        dict(
            plan=runtime,
            frozen_file=router_file.read_text(),
            linked_selector_sha256=sha(Path(selector.__file__)),
            linked_policy=selector.POLICY,
            linked_freeze=selections,
        ),
    )
    save_frozen(out / "native-original.json", native)
    preflight(config, out, selector, native_quality_receipt_sha256=None)


def save_frozen(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("immutable preparation differs: " + str(path))
    else:
        save(path, value)


def preflight(config, out, selector, **extra):
    from kvt_vllm import inkling_linked_anchor_panel, inkling_linked_anchor_runtime

    module = inkling_linked_anchor_panel if out.name == "service64" else inkling_linked_anchor_runtime
    value = dict(
        registration_sha256=REGISTRATION,
        runtime_sha256=sha(out / "runtime-only.json"),
        selector_sha256=sha(Path(selector.__file__)),
        implementation_sha256=module.implementation(),
        source_bundle_sha256=sha(Path(config["output"]) / "code.tar.gz"),
        planned_stock_requests=64 if out.name == "service64" else 3,
        planned_candidate_requests=128 if out.name == "service64" else 9,
        cold_prompts=True,
        fresh_native_head=True,
        synthetic_warmups=0,
        sealed_access=False,
        **extra,
    )
    if (out / "preflight.json").exists():
        value["created_unix"] = read(out / "preflight.json")["created_unix"]
    else:
        value["created_unix"] = time.time()
    save_frozen(out / "preflight.json", value)
    save_frozen(out / "quality-gate.json", value)


def cpu(config, args, logfile):
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "--runtime=runc",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cpus=8",
        "--memory=64g",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "PYTHONPATH=/code",
        "-v",
        config["code"] + ":/code:ro",
        "-v",
        config["output"] + ":" + config["output"],
        "-v",
        config["models"] + ":" + config["models"] + ":ro",
        "--entrypoint",
        "python3",
        config["image"],
        "-P",
        "-m",
        "scripts.inkling_anchor_speed_run",
        *args,
    ]
    with Path(logfile).open("w") as stream:
        sp.run(command, stdout=stream, stderr=sp.STDOUT, check=True)


def phase(config, out, name, callback):
    outcome = out / (name + "-phase-outcome.json")
    if outcome.exists():
        if read(outcome)["status"] != "complete":
            raise RuntimeError("prior failed phase; no repeat")
        return
    save(out / "status.json", dict(stage="waiting_shared_lease", phase=name))
    lease = acquire(config, out)
    try:
        with (out / (name + "-phase-intent.json")).open("x") as stream:
            json.dump(
                dict(started_unix=time.time(), preflight_sha256=sha(out / "preflight.json"), automatic_retry=False),
                stream,
            )
        save(out / "status.json", dict(stage="running", phase=name))
        callback()
        save(outcome, dict(status="complete", finished_unix=time.time()))
    except Exception as error:
        save(outcome, dict(status="error", error=repr(error), finished_unix=time.time()))
        raise
    finally:
        fcntl.flock(lease, fcntl.LOCK_UN)
        lease.close()


def stock_bundle(bundle, length):
    # Only scheduling metadata changes; actual input arrays, IDs and source plan hash are untouched.
    plan = copy.deepcopy(bundle["plan"])
    for job in plan["items"]:
        job["declared_window"] = length
        job.setdefault("source_task", job.get("task", "development"))
    return dict(plan=plan)


def export(config, out):
    destination = Path(config["export"]) / out.name
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    archive = destination / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        candidates = [
            p
            for p in out.rglob("*")
            if p.is_file()
            and "reference-extracted" not in p.parts
            and "store" not in p.parts
            and (not p.name.endswith("-inspect.json") or p.relative_to(out).parts[:2] == ("baseline", "source"))
            and p.suffix not in (".pt", ".bin")
        ]
        for p in sorted(candidates):
            name = str(p.relative_to(out))
            files[name] = sha(p)
            stream.add(p, arcname=name)
        p = Path(config["output"]) / "code.tar.gz"
        files["code.tar.gz"] = sha(p)
        stream.add(p, arcname="code.tar.gz")
    save(
        destination / "export-complete.json",
        dict(
            files=files,
            archive_sha256=sha(archive),
            window=out.name if out.name == "service64" else int(out.name),
            registration_sha256=REGISTRATION,
            preflight_sha256=sha(out / "preflight.json"),
            verifier=dict(
                module="scripts.inkling_anchor_speed_verify",
                function="verify_panel64" if out.name == "service64" else "verify_long",
                source_sha256=sha(Path(config["code"]) / "scripts/inkling_anchor_speed_verify.py"),
            ),
            status=read(out / "status.json"),
        ),
    )


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu(config, ["--config", str(root / "config.json"), "--prepare"], root / "prepare.log")
        for cell in ("131072", "262144", "service64"):
            out = root / cell
            cfg = dict(
                config,
                inputs=str(out / "runtime-only.json"),
                shared_directory="/dev/shm/inkling-anchor-speed-" + cell,
                backend_module="kvt_vllm.inkling_linked_anchor_panel"
                if cell == "service64"
                else "kvt_vllm.inkling_linked_anchor_runtime",
            )
            n = 64 if cell == "service64" else 3
            length = 32768 if cell == "service64" else int(cell)
            spec = dict(
                length=length,
                small_kv_bytes=13 * 2**30,
                mini_kv_bytes=6 * 2**30,
                receiver_max_model_len=32769 if n == 64 else 8192,
            )
            chosen = (
                read(out / "native-original.json")["items"]
                if n == 64
                else [j for j in read(out / "runtime-only.json")["plan"]["items"] if j["declared_window"] == length]
            )
            cfg.update(
                stock_case_count=n,
                stock_container_prefix="inkling-anchor-stock",
                panel_intent=dict(
                    planned_native_controls=64 if n == 64 else 0,
                    planned_selective_requests=22 if n == 64 else 6,
                    planned_native_fallback_requests=42 if n == 64 else 0,
                    additional_native_head_captures=22 if n == 64 else 6,
                    bounded_donor_forwards=22 if n == 64 else 6,
                    planned_candidate_arm="frozen-anchor",
                    max_donor_tokens=1024,
                    planned_prompt_ids=[j["uid"] for j in chosen],
                ),
            )
            bundle = (
                stock_bundle(dict(plan=read(out / "native-original.json")), length)
                if n == 64
                else read(out / "runtime-only.json")
            )
            try:
                phase(
                    cfg,
                    out,
                    "stock",
                    lambda cfg=cfg, spec=spec, out=out, bundle=bundle: stock_run(cfg, spec, out, bundle),
                )

                def mapped(cfg=cfg, spec=spec, out=out, length=length):
                    run_profile(cfg, spec, out)
                    if read(out / "profiles" / str(length) / "outcome.json")["status"] != "complete":
                        raise RuntimeError("candidate profile failed; raw outcome retained")

                phase(cfg, out, "mapped", mapped)
                cpu(config, ["--config", str(root / "config.json"), "--verify", cell], out / "verify.log")
                save(out / "status.json", dict(stage="complete", verified=True))
            except Exception as error:
                save(out / "status.json", dict(stage="error", error=repr(error), automatic_retry=False))
            export(config, out)
            time.sleep(config.get("yield_between_phases_seconds", 30))
        save(
            root / "status.json",
            dict(
                stage="complete", cells={c: read(root / c / "status.json") for c in ("131072", "262144", "service64")}
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify")
    a = p.parse_args()
    cfg = read(a.config)
    if a.prepare:
        prepare(cfg)
    elif a.verify:
        from scripts.inkling_anchor_speed_verify import verify_long, verify_panel64

        fn = verify_panel64 if a.verify == "service64" else verify_long
        path = Path(cfg["output"]) / a.verify
        fn(path, cfg["models"] + "/Mini/tokenizer.json", write=True)
        fn(path, cfg["models"] + "/Mini/tokenizer.json")
    else:
        run(cfg)
