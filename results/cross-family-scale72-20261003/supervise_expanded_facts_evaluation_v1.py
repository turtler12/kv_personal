"""Supervise the development-only expanded-facts evaluation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "expanded-facts-evaluation-src-v1"
TRAIN_SOURCE = ROOT / "expanded-facts-src-v1"
TRAIN_OUTPUT = ROOT / "expanded-facts-v1"
OUTPUT = ROOT / "expanded-facts-evaluation-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
SOURCE_FILES = {"evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"}
TRAINING_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
TRAINING_CONFIG_SHA256: str | None = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAINING_DONE_SHA256: str | None = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
TRAINING_CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2",
}
TRAINING_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/smoke/DONE.json": "224674027ccabeb652101604354b8e64623667eb8d234dcbd0583b3f53638722",
    "expanded-facts-v1-supervisor.json": "71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845",
    "expanded-facts-v1-registry-exit.json": "ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0",
    "expanded-facts-v1-prepare-exit.json": "b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7",
    "expanded-facts-v1-audit-exit.json": "07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589",
    "expanded-facts-v1-smoke-exit.json": "80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893",
    "expanded-facts-v1-train-exit.json": "edfce4c8cb4482c4dbe7c5f94934ed3416bdf6269d856a1db358cc51cf83cd22",
}
ACCEPTANCE_GATE_COUNT = 79


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_owned(path: Path, value: dict[str, Any]) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("evaluation receipt is owned by another supervisor")
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(partial, path)


def require_pins() -> None:
    expected_checkpoints = {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
    expected_proofs = {
        "training-identity-registry-v1/DONE.json", "expanded-facts-v1/prepare/DONE.json",
        "expanded-facts-v1/prepare/independent-audit.json", "expanded-facts-v1/smoke/DONE.json",
        "expanded-facts-v1-supervisor.json",
        *{f"expanded-facts-v1-{stage}-exit.json"
          for stage in ("registry", "prepare", "audit", "smoke", "train")},
    }
    values: dict[str, str | None] = {
        "training_config": TRAINING_CONFIG_SHA256, "training_done": TRAINING_DONE_SHA256,
        **TRAINING_CHECKPOINT_SHA256, **TRAINING_PROOF_SHA256,
    }
    if set(TRAINING_CHECKPOINT_SHA256) != expected_checkpoints or set(TRAINING_PROOF_SHA256) != expected_proofs:
        raise RuntimeError("expanded-facts terminal pin inventory differs")
    unresolved = sorted(name for name, value in values.items()
                        if not isinstance(value, str) or len(value) != 64)
    if unresolved:
        raise RuntimeError("unresolved immutable training pins: " + ", ".join(unresolved))


def inherited_lock_fd() -> int:
    raw = os.environ.get(LOCK_ENV)
    if raw is None or not raw.isdecimal():
        raise RuntimeError("evaluation requires inherited campaign lock")
    fd = int(raw)
    lock_stat = os.fstat(fd)
    path_stat = (ROOT / "h100-campaign.lock").stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("inherited campaign lock descriptor differs")
    with (ROOT / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("inherited campaign lock is not held")
    return fd


def _manifest(directory: Path, version: str, files: set[str]) -> str:
    path = directory / "deployment-manifest.json"
    value = read(path)
    if value.get("version") != version or set(value.get("files", {})) != files:
        raise RuntimeError("immutable source manifest differs: " + version)
    if set(item.name for item in directory.iterdir()) != {*files, "deployment-manifest.json"}:
        raise RuntimeError("immutable source directory has unexpected files: " + version)
    if any(sha(directory / name) != digest for name, digest in value["files"].items()):
        raise RuntimeError("immutable source bytes differ: " + version)
    return sha(path)


def verify_sources() -> dict[str, str]:
    evaluation_manifest = _manifest(SOURCE, SOURCE.name, SOURCE_FILES)
    training = read(TRAIN_SOURCE / "deployment-manifest.json")
    training_manifest = sha(TRAIN_SOURCE / "deployment-manifest.json")
    if training.get("version") != TRAIN_SOURCE.name or training_manifest != TRAINING_SOURCE_SHA256:
        raise RuntimeError("expanded-facts training source differs")
    if any(sha(TRAIN_SOURCE / name) != digest for name, digest in training.get("files", {}).items()):
        raise RuntimeError("expanded-facts training source bytes differ")
    production = ROOT / "src-v10/deployment-manifest.json"
    if sha(production) != PRODUCTION_MANIFEST_SHA256:
        raise RuntimeError("production source manifest differs")
    production_value = read(production)
    if production_value.get("version") != "src-v10" or not isinstance(production_value.get("files"), dict):
        raise RuntimeError("production source manifest shape differs")
    if any(sha(ROOT / "src-v10" / name) != digest
           for name, digest in production_value["files"].items()):
        raise RuntimeError("production source bytes differ")
    return {
        "evaluation_source_manifest_sha256": evaluation_manifest,
        "training_source_manifest_sha256": training_manifest,
        "production_source_manifest_sha256": sha(production),
        "evaluator_sha256": sha(SOURCE / "evaluate_expanded_facts_v1.py"),
    }


def evaluator_module() -> Any:
    path = SOURCE / "evaluate_expanded_facts_v1.py"
    spec = importlib.util.spec_from_file_location("expanded_facts_evaluator_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen evaluator")
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("imported evaluator path differs")
    return module


def verify_training_preparation(training_manifest: str) -> dict[str, Any]:
    """Run the frozen producer's independent preparation admission."""
    path = TRAIN_SOURCE / "prepare_expanded_facts_v1.py"
    spec = importlib.util.spec_from_file_location("expanded_facts_preparation_guard", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import preparation guard")
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
        if sha(TRAIN_SOURCE / "deployment-manifest.json") != training_manifest:
            raise RuntimeError("training manifest changed during preparation admission")
        _, proof = module.load_prepared(ROOT, TRAIN_OUTPUT, TRAIN_SOURCE / "policy.json")
        return proof
    finally:
        sys.dont_write_bytecode = prior


def verify_completed_training(evaluator: Any) -> dict[str, Any]:
    require_pins()
    manifest = sha(TRAIN_SOURCE / "deployment-manifest.json")
    verify_training_preparation(manifest)
    config, checkpoints, provenance = evaluator.verify_training(ROOT)
    expected = [TRAIN_OUTPUT / "train/checkpoints" / name for name in TRAINING_CHECKPOINT_SHA256]
    if checkpoints != expected:
        raise RuntimeError("verified checkpoint cadence differs")
    supervisor_path = ROOT / "expanded-facts-v1-supervisor.json"
    supervisor = read(supervisor_path)
    stages = supervisor.get("completed")
    if (supervisor.get("status") != "training_complete_evaluation_pending"
            or supervisor.get("candidate") != TRAIN_OUTPUT.name
            or supervisor.get("source_manifest_sha256") != manifest
            or not isinstance(stages, list)
            or [row.get("stage") for row in stages] != ["registry", "prepare", "audit", "smoke", "train"]
            or any(row.get("exit_code") != 0 for row in stages)):
        raise RuntimeError("expanded-facts training supervisor lineage differs")
    for row in stages:
        exit_path = ROOT / f"expanded-facts-v1-{row['stage']}-exit.json"
        if read(exit_path) != row or row.get("terminal_sha256") != sha(
                {"registry": ROOT / "training-identity-registry-v1/DONE.json",
                 "prepare": TRAIN_OUTPUT / "prepare/DONE.json",
                 "audit": TRAIN_OUTPUT / "prepare/independent-audit.json",
                 "smoke": TRAIN_OUTPUT / "smoke/DONE.json",
                 "train": TRAIN_OUTPUT / "train/DONE.json"}[row["stage"]]):
            raise RuntimeError("expanded-facts stage receipt differs: " + row["stage"])
    actual = {
        "training_config": sha(TRAIN_OUTPUT / "config.json"),
        "training_done": sha(TRAIN_OUTPUT / "train/DONE.json"),
        **{path.name: sha(path) for path in checkpoints},
        **{name: sha(ROOT / name) for name in TRAINING_PROOF_SHA256},
    }
    frozen = {"training_config": TRAINING_CONFIG_SHA256, "training_done": TRAINING_DONE_SHA256,
              **TRAINING_CHECKPOINT_SHA256, **TRAINING_PROOF_SHA256}
    if actual != frozen:
        raise RuntimeError("expanded-facts terminal bytes differ from frozen pins")
    return {
        "candidate": config["candidate"], "config_sha256": actual["training_config"],
        "train_done_sha256": actual["training_done"],
        "checkpoint_sha256": {path.name: sha(path) for path in checkpoints},
        "preparation_audit_sha256": sha(TRAIN_OUTPUT / "prepare/independent-audit.json"),
        "training_supervisor_sha256": sha(supervisor_path),
        "training_stage_receipts_sha256": {
            row["stage"]: sha(ROOT / f"expanded-facts-v1-{row['stage']}-exit.json") for row in stages},
        "evaluator_training_provenance": provenance,
    }


def gpu_admission() -> dict[str, Any]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    devices = [[part.strip() for part in line.split(",")] for line in query.splitlines() if line]
    selected = [row for row in devices if int(row[0]) in range(4)]
    chosen = {row[1] for row in selected}
    if len(selected) != 4 or {int(row[0]) for row in selected} != set(range(4)) or any(
            int(row[2]) < 74000 for row in selected):
        raise RuntimeError("GPUs 0-3 lack frozen evaluation capacity")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    if any(line.split(",")[0].strip() in chosen for line in processes.splitlines()):
        raise RuntimeError("selected evaluation GPU already has a compute process")
    return {"time": time.time(), "gpus": selected, "compute_processes_sha256": hashlib.sha256(processes.encode()).hexdigest()}


def require_fresh() -> None:
    paths = [OUTPUT, ROOT / f"{OUTPUT.name}-development-supervisor.json",
             ROOT / f"{OUTPUT.name}-development-exit.json", ROOT / f"{OUTPUT.name}-development-supervisor.log",
             ROOT / f"{OUTPUT.name}-development-FAILED.json", ROOT / f"{OUTPUT.name}-final-supervisor.json",
             ROOT / f"{OUTPUT.name}-final-exit.json", ROOT / f"{OUTPUT.name}-final-FAILED.json"]
    if any(path.exists() for path in paths):
        raise FileExistsError("expanded-facts evaluation or final attempt already exists")


def validate_done(path: Path, code: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
    done = read(path)
    if type(code) is not int or type(done.get("exit_code")) is not int or type(done.get("accepted")) is not bool:
        raise RuntimeError("development DONE scalar types differ")
    accepted = done["accepted"]
    verdict = "ACCEPTED.json" if accepted else "REJECTED.json"
    other_verdict = "REJECTED.json" if accepted else "ACCEPTED.json"
    if not (path.parent / verdict).is_file() or (path.parent / other_verdict).exists():
        raise RuntimeError("development verdict markers are not mutually exclusive")
    verdict_value = read(path.parent / verdict)
    gates = verdict_value.get("acceptance_gates")
    if (done.get("schema_version") != "scale72-length-adaptation-evaluation/v1"
            or done.get("raw_rows") != 3840 or done.get("exit_code") != code
            or done.get("verdict") != verdict or code != (0 if accepted else 2)
            or not isinstance(gates, dict) or len(gates) != ACCEPTANCE_GATE_COUNT
            or any(type(value) is not bool for value in gates.values()) or accepted != all(gates.values())):
        raise RuntimeError("development DONE contract differs")
    return done, verdict_value, accepted


def selection_products() -> dict[str, dict[str, str]]:
    stage = OUTPUT / "development"
    products: dict[str, dict[str, str]] = {}
    for step in (0, 128, 256, 384, 512):
        rows = stage / f"selection-step-{step:05d}.jsonl"
        summary = stage / f"selection-step-{step:05d}.summary.json"
        if len(rows.read_text().splitlines()) != 512:
            raise RuntimeError("selection product row count differs")
        products[str(step)] = {"rows": sha(rows), "summary": sha(summary)}
    return products


def verify_development(evaluator: Any, checkpoints: dict[str, str], code: int) -> tuple[dict[str, Any], bool]:
    stage = OUTPUT / "development"
    done, verdict, accepted = validate_done(stage / "DONE.json", code)
    selection = read(stage / "selection.json")
    rows = [json.loads(line) for line in (stage / "paired-rows.jsonl").read_text().splitlines() if line]
    summary = read(stage / "paired-summary.json")
    scale72, _, _ = evaluator.production(ROOT)
    recomputed = scale72._development_acceptance(summary, rows)
    candidates = selection.get("candidates")
    selected = Path(selection.get("checkpoint", ""))
    verdict_name = "ACCEPTED.json" if accepted else "REJECTED.json"
    bindings = {
        "selection_sha256": stage / "selection.json", "paired_cases_sha256": stage / "paired-cases.json",
        "paired_rows_sha256": stage / "paired-rows.jsonl", "paired_summary_sha256": stage / "paired-summary.json",
        "verdict_sha256": stage / verdict_name,
    }
    if (len(rows) != 3840 or verdict.get("acceptance_gates") != recomputed
            or not isinstance(candidates, list)
            or [row.get("step") for row in candidates] != [0, 128, 256, 384, 512]
            or selected.parent != TRAIN_OUTPUT / "train/checkpoints"
            or selected != TRAIN_OUTPUT / "train/checkpoints" / selected.name
            or selected.name not in checkpoints or not selected.is_file()
            or checkpoints[selected.name] != selection.get("checkpoint_sha256")
            or sha(selected) != selection.get("checkpoint_sha256")
            or any(done.get(field) != sha(path) for field, path in bindings.items())):
        raise RuntimeError("development scientific evidence differs")
    return {
        "done_sha256": sha(stage / "DONE.json"), "verdict_sha256": done["verdict_sha256"],
        "selection_sha256": done["selection_sha256"], "paired_rows_sha256": done["paired_rows_sha256"],
        "failed_gates": verdict.get("failed_gates", []),
        "selection_products_sha256": selection_products(),
    }, accepted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development",), default="development")
    args = parser.parse_args(argv)
    if args.phase != "development":
        raise ValueError("expanded-facts final evaluation is disabled")
    lock_fd = inherited_lock_fd()
    require_pins()
    require_fresh()
    sources = verify_sources()
    evaluator = evaluator_module()
    training = verify_completed_training(evaluator)
    admission = gpu_admission()
    receipt_path = ROOT / f"{OUTPUT.name}-development-supervisor.json"
    receipt: dict[str, Any] = {
        "campaign": OUTPUT.name, "phase": "development", "status": "running",
        "pid": os.getpid(), "started": time.time(), "completed": [],
        "source_version": SOURCE.name, "training_campaign": TRAIN_OUTPUT.name,
        **sources, "verified_training": training, "gpu_admission": admission,
        "development_only": True, "final_data_used": False,
    }
    write_new(receipt_path, receipt)
    command = [str(PYTHON), "-u", str(SOURCE / "evaluate_expanded_facts_v1.py"),
               "--root", str(ROOT), "--output", str(OUTPUT), "--stage", "development"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3", LOCK_ENV: str(lock_fd),
           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    log_path = ROOT / f"{OUTPUT.name}-development-supervisor.log"
    try:
        started = time.time()
        with log_path.open("x") as log:
            child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            receipt["worker_pid"] = child.pid
            update_owned(receipt_path, receipt)
            code = child.wait()
        done_path = OUTPUT / "development/DONE.json"
        exit_record: dict[str, Any] = {
            "stage": "development", "worker_pid": child.pid, "exit_code": code,
            "started": started, "finished": time.time(),
        }
        if done_path.is_file():
            exit_record["done_sha256"] = sha(done_path)
        write_new(ROOT / f"{OUTPUT.name}-development-exit.json", exit_record)
        receipt["completed"].append(exit_record)
        update_owned(receipt_path, receipt)
        if code not in (0, 2) or not done_path.is_file():
            raise RuntimeError(f"development runtime failed with exit {code}; preserve this attempt")
        development, accepted = verify_development(
            evaluator, training["checkpoint_sha256"], code
        )
        receipt["development_acceptance" if accepted else "development_rejection"] = development
        receipt["status"] = ("development_complete_independent_audit_pending"
                             if accepted else "development_rejected")
        update_owned(receipt_path, receipt)
        if any(path.exists() for path in (
                OUTPUT / "final", ROOT / f"{OUTPUT.name}-final-supervisor.json",
                ROOT / f"{OUTPUT.name}-final-exit.json", ROOT / f"{OUTPUT.name}-final-FAILED.json")):
            raise RuntimeError("final evaluation artifact appeared during development")
        return 0
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       error_sha256=hashlib.sha256(str(exc).encode()).hexdigest())
        receipt["traceback_sha256"] = hashlib.sha256(traceback.format_exc().encode()).hexdigest()
        update_owned(receipt_path, receipt)
        failed = ROOT / f"{OUTPUT.name}-development-FAILED.json"
        if not failed.exists():
            write_new(failed, {key: receipt[key] for key in (
                "campaign", "phase", "status", "error_type", "error_sha256", "traceback_sha256")})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
