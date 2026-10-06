"""Run expanded-facts preparation, audit, smoke, and training exactly once."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "expanded-facts-src-v1"
OUTPUT = ROOT / "expanded-facts-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MANIFEST_FILES = {
    "prepare_expanded_facts_v1.py",
    "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py",
    "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py",
    "supervise_expanded_facts_v1.py",
    "policy.json",
    "dev-next-iteration-analysis-v15.md",
    "independent-early-layer-validation.json",
}
PLAN_SHA256 = "f0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29"
EARLY_LAYER_AUDIT_SHA256 = "a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11"
HARDEST_AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_owned(path: Path, value: dict[str, Any]) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("supervisor receipt belongs to another process")
    temporary = path.with_suffix(".partial")
    write_new(temporary, value)
    os.replace(temporary, path)


def safe(relative: str) -> Path:
    path = ROOT.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked campaign path")
    return path


def inherited_lock_fd() -> int:
    raw = os.environ.get(LOCK_ENV)
    if raw is None or not raw.isdecimal():
        raise RuntimeError("expanded-facts supervisor requires the inherited campaign lock")
    fd = int(raw)
    lock_stat = os.fstat(fd)
    path_stat = safe("h100-campaign.lock").stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("inherited campaign lock descriptor differs")
    with safe("h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("inherited campaign lock is not held")
    return fd


def verify_source() -> tuple[str, str, dict[str, Any], dict[str, str]]:
    manifest_path = SOURCE / "deployment-manifest.json"
    manifest = read(manifest_path)
    if (
        manifest.get("version") != SOURCE.name
        or set(manifest.get("files", {})) != MANIFEST_FILES
        or set(path.name for path in SOURCE.iterdir()) != {*MANIFEST_FILES, "deployment-manifest.json"}
        or any(sha(SOURCE / name) != digest for name, digest in manifest["files"].items())
    ):
        raise ValueError("immutable expanded-facts source differs")
    if (
        sha(SOURCE / "dev-next-iteration-analysis-v15.md") != PLAN_SHA256
        or sha(SOURCE / "independent-early-layer-validation.json") != EARLY_LAYER_AUDIT_SHA256
    ):
        raise ValueError("expanded-facts policy, plan, or predecessor audit differs")
    audit = read(SOURCE / "independent-early-layer-validation.json")
    policy = read(SOURCE / "policy.json")
    if (
        audit.get("protocol_valid") is not True
        or audit.get("diagnostic_only") is not True
        or audit.get("final_data_used") is not False
        or audit.get("scientific_acceptance_evaluated") is not False
        or policy.get("candidate") != OUTPUT.name
        or policy.get("source_version") != SOURCE.name
        or policy.get("plan_sha256") != PLAN_SHA256
        or policy.get("schema_version") != "scale72-expanded-facts-policy/v1"
        or policy.get("input_sha256", {}).get(
            "expanded-facts-src-v1/independent-early-layer-validation.json")
        != EARLY_LAYER_AUDIT_SHA256
    ):
        raise ValueError("expanded-facts policy identity or predecessor evidence differs")
    sources = policy.get("source_files_sha256")
    if sources != {name: digest for name, digest in manifest["files"].items() if name != "policy.json"}:
        raise ValueError("expanded-facts policy source bindings differ")
    inputs = policy.get("input_sha256")
    if not isinstance(inputs, dict):
        raise ValueError("expanded-facts input bindings differ")
    for relative, digest in inputs.items():
        path = SOURCE / "independent-early-layer-validation.json" if relative == (
            "expanded-facts-src-v1/independent-early-layer-validation.json") else safe(relative)
        if sha(path) != digest:
            raise ValueError("expanded-facts frozen input differs: " + relative)
    hard_path = safe("hardest-record-color-evaluation-v1/independent-development-validation.json")
    hard = read(hard_path)
    if (sha(hard_path) != HARDEST_AUDIT_SHA256
            or policy.get("input_sha256", {}).get(
                "hardest-record-color-evaluation-v1/independent-development-validation.json")
            != HARDEST_AUDIT_SHA256
            or hard.get("protocol_valid") is not True
            or hard.get("scientific_acceptance_passed") is not False):
        raise ValueError("canonical hardest-record-color rejection differs")
    done = safe("early-layer-paired-v1/DONE.json")
    rows = safe("early-layer-paired-v1/rows.jsonl")
    provenance = safe("early-layer-paired-v1/provenance.json")
    done_value = read(done)
    if (sha(done) != audit.get("diagnostic_done_sha256")
            or sha(rows) != audit.get("rows_sha256")
            or done_value.get("rows_sha256") != sha(rows)
            or done_value.get("provenance_sha256") != sha(provenance)
            or done_value.get("requests") != 2816):
        raise ValueError("completed early-layer diagnostic anchors differ")
    return sha(manifest_path), sha(SOURCE / "policy.json"), policy, dict(manifest["files"])


def refuse_forbidden_artifacts() -> None:
    campaigns = ("hardest-record-color-evaluation-v1", "early-layer-paired-v1", OUTPUT.name,
                 "expanded-facts-evaluation-v1")
    forbidden = [safe(f"{campaign}/final") for campaign in campaigns]
    forbidden += [safe(f"{campaign}-final{suffix}") for campaign in campaigns
                  for suffix in ("-supervisor.json", "-exit.json", "-FAILED.json", ".log",
                                 "-launch.json", "-launch-RESERVED.json", "-launch-FAILED.json")]
    forbidden.append(OUTPUT / "development")
    if any(path.exists() for path in forbidden):
        raise ValueError("expanded-facts training refuses development or final artifacts")


def stage_paths(stage: str) -> tuple[Path, Path]:
    return safe(f"{OUTPUT.name}-{stage}.log"), safe(f"{OUTPUT.name}-{stage}-exit.json")


def stage_terminal(stage: str) -> Path:
    return {
        "registry": safe("training-identity-registry-v1/DONE.json"),
        "prepare": OUTPUT / "prepare/DONE.json",
        "audit": OUTPUT / "prepare/independent-audit.json",
        "smoke": OUTPUT / "smoke/DONE.json",
        "train": OUTPUT / "train/DONE.json",
    }[stage]


def require_fresh_stage(stage: str) -> None:
    log, exit_receipt = stage_paths(stage)
    paths = [log, exit_receipt]
    if stage == "registry":
        paths.append(safe("training-identity-registry-v1"))
    elif stage == "prepare":
        paths.append(OUTPUT)
    elif stage == "audit":
        paths.extend(OUTPUT / "prepare" / name for name in (
            "audit-RESERVED.json", "audit-FAILED.json", "independent-audit.json"))
    else:
        paths.extend((OUTPUT / stage, safe(f"{OUTPUT.name}-{stage}-FAILED.json")))
    if any(path.exists() for path in paths):
        raise FileExistsError("expanded-facts stage already attempted: " + stage)


def gpu_admission() -> dict[str, Any]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    devices = [line.split(", ") for line in query.strip().splitlines()]
    chosen = {row[1] for row in devices if int(row[0]) in range(4)}
    if len(chosen) != 4 or any(int(row[2]) < 74000 for row in devices if row[1] in chosen):
        raise RuntimeError("selected GPUs 0-3 lack 74000 MiB free each")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    if any(len(fields := line.split(", ")) >= 2 and fields[1] in chosen
           for line in processes.strip().splitlines()):
        raise RuntimeError("selected GPU already has a compute process")
    return {"time": time.time(), "gpus": devices, "compute_processes": processes}


def command_for(stage: str) -> list[str]:
    if stage == "registry":
        return [str(PYTHON), "-u", str(SOURCE / "build_training_identity_registry_v1.py"),
                "--root", str(ROOT)]
    script = SOURCE / ("prepare_expanded_facts_v1.py" if stage in ("prepare", "audit")
                       else "train_expanded_facts_v1.py")
    return [str(PYTHON), "-u", str(script), stage, "--root", str(ROOT),
            "--output", str(OUTPUT), "--policy", str(SOURCE / "policy.json")]


def run_stage(stage: str, receipt: dict[str, Any], receipt_path: Path, lock_fd: int) -> dict[str, Any]:
    require_fresh_stage(stage)
    admission = {"cpu_only": True} if stage in ("registry", "prepare", "audit") else gpu_admission()
    command = command_for(stage)
    log_path, exit_path = stage_paths(stage)
    env = {**os.environ,
           "CUDA_VISIBLE_DEVICES": "" if stage in ("registry", "prepare", "audit") else "0,1,2,3",
           LOCK_ENV: str(lock_fd), "SCALE72_IDENTITY_REGISTRY_LOCK_FD": str(lock_fd),
           "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8",
           "MKL_NUM_THREADS": "8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    receipt.update(status="running", stage=stage, command=command, stage_admission=admission)
    update_owned(receipt_path, receipt)
    started = time.time()
    with log_path.open("x") as log:
        child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        receipt["worker_pid"] = child.pid
        update_owned(receipt_path, receipt)
        code = child.wait()
    terminal = stage_terminal(stage)
    result: dict[str, Any] = {"stage": stage, "worker_pid": child.pid, "exit_code": code,
                              "started": started, "finished": time.time(), "admission": admission}
    if terminal.is_file():
        result["terminal_sha256"] = sha(terminal)
    write_new(exit_path, result)
    receipt["completed"].append(result)
    update_owned(receipt_path, receipt)
    if code != 0:
        raise RuntimeError(f"{stage} failed with exit code {code}; preserve this attempt")
    if not terminal.is_file():
        raise RuntimeError("successful stage lacks terminal evidence: " + stage)
    return result


def verify_preparation() -> dict[str, str]:
    paths = {
        "prepare_done_sha256": OUTPUT / "prepare/DONE.json",
        "independent_audit_sha256": OUTPUT / "prepare/independent-audit.json",
        "config_sha256": OUTPUT / "config.json",
    }
    hashes = {field: sha(path) for field, path in paths.items()}
    done, audit = read(paths["prepare_done_sha256"]), read(paths["independent_audit_sha256"])
    if (
        done.get("status") != "complete"
        or audit.get("validation_passed") is not True
        or audit.get("prepare_done_sha256") != hashes["prepare_done_sha256"]
        or audit.get("config_sha256") != hashes["config_sha256"]
        or audit.get("cpu_only") is not True
        or audit.get("cuda_initialized") is not False
    ):
        raise ValueError("independent expanded-facts preparation proof differs")
    return hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    lock_fd = inherited_lock_fd()
    refuse_forbidden_artifacts()
    source_manifest_hash, policy_hash, policy, source_files = verify_source()
    receipt_path = safe(f"{OUTPUT.name}-supervisor.json")
    failure_path = safe(f"{OUTPUT.name}-FAILED.json")
    if receipt_path.exists() or failure_path.exists():
        raise FileExistsError("expanded-facts supervisor already attempted")
    for stage in ("registry", "prepare", "audit", "smoke", "train"):
        require_fresh_stage(stage)
    receipt: dict[str, Any] = {
        "pid": os.getpid(), "status": "starting", "stage": "admission", "started": time.time(),
        "candidate": OUTPUT.name, "source_version": SOURCE.name,
        "source_manifest_sha256": source_manifest_hash, "source_files_sha256": source_files,
        "policy_sha256": policy_hash, "early_layer_audit_sha256": EARLY_LAYER_AUDIT_SHA256,
        "lock_inode": os.fstat(lock_fd).st_ino, "completed": [],
        "development_or_final_evaluated": False,
    }
    write_new(receipt_path, receipt)
    try:
        run_stage("registry", receipt, receipt_path, lock_fd)
        run_stage("prepare", receipt, receipt_path, lock_fd)
        run_stage("audit", receipt, receipt_path, lock_fd)
        preparation = verify_preparation()
        run_stage("smoke", receipt, receipt_path, lock_fd)
        run_stage("train", receipt, receipt_path, lock_fd)
        if verify_source() != (source_manifest_hash, policy_hash, policy, source_files) or verify_preparation() != preparation:
            raise ValueError("expanded-facts source or preparation changed during training")
        refuse_forbidden_artifacts()
        receipt.update(status="training_complete_evaluation_pending", stage="complete",
                       preparation=preparation, finished=time.time())
        update_owned(receipt_path, receipt)
        return 0
    except BaseException as error:
        write_new(failure_path, {"status": "failed", "stage": receipt.get("stage"),
                                 "error": repr(error), "traceback": traceback.format_exc(),
                                 "time": time.time()})
        receipt.update(status="failed", has_failure=True, finished=time.time())
        update_owned(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
