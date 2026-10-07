"""Fresh-final evaluation for the independently accepted expanded-facts candidate."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
BASE_SOURCE_NAME = "expanded-facts-evaluation-src-v1"
BASE_OUTPUT_NAME = "expanded-facts-evaluation-v1"
OUTPUT_NAME = "expanded-facts-fresh-final-v1"
BASE_MANIFEST_SHA256 = "d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128"
BASE_FILES = {"evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"}
BASE_EVALUATOR_SHA256 = "eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2"
BASE_SUPERVISOR_SHA256 = "b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8"
SELECTED_CHECKPOINT = "step-00512.pt"
SELECTED_CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
TRAINING_CONFIG_SHA256 = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAINING_DONE_SHA256 = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
TRAINING_CHECKPOINT_SHA256 = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    SELECTED_CHECKPOINT: SELECTED_CHECKPOINT_SHA256,
}
ACCEPTANCE_GATE_COUNT = 79
EXPECTED_CASES = 256
EXPECTED_ROWS = 3840
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"

# Filled only after the independent development and completed CPU audits are canonical.
INDEPENDENT_DEVELOPMENT_SHA256: str | None = '6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b'
CPU_AUDIT_SHA256: dict[str, str | None] = {'completed-expanded-facts-audit-src-v1/deployment-manifest.json': '089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5', 'expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json': 'f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270', 'expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json': 'b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0', 'expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json': '62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd', 'expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json': '2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d'}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")


def require_pins() -> None:
    expected = {
        "completed-expanded-facts-audit-src-v1/deployment-manifest.json",
        "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json",
        "expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json",
        "expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json",
        "expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json",
    }
    if set(CPU_AUDIT_SHA256) != expected:
        raise RuntimeError("fresh-final CPU audit pin inventory differs")
    values = {"independent-development-validation.json": INDEPENDENT_DEVELOPMENT_SHA256,
              **CPU_AUDIT_SHA256}
    unresolved = sorted(name for name, value in values.items()
                        if not isinstance(value, str) or len(value) != 64)
    if unresolved:
        raise RuntimeError("unresolved fresh-final admission pins: " + ", ".join(unresolved))


def inherited_lock_fd(root: Path) -> int:
    raw = os.environ.get(LOCK_ENV)
    if raw is None or not raw.isdecimal():
        raise RuntimeError("fresh-final evaluator requires inherited campaign lock")
    fd = int(raw)
    lock_stat = os.fstat(fd)
    path_stat = (root / "h100-campaign.lock").stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("fresh-final inherited lock descriptor differs")
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("fresh-final inherited campaign lock is not held")
    return fd


def _load_base(root: Path) -> Any:
    source = root / BASE_SOURCE_NAME
    manifest_path = source / "deployment-manifest.json"
    manifest = read(manifest_path)
    if (sha(manifest_path) != BASE_MANIFEST_SHA256
            or manifest.get("version") != BASE_SOURCE_NAME
            or set(manifest.get("files", {})) != BASE_FILES
            or set(path.name for path in source.iterdir()) != BASE_FILES | {"deployment-manifest.json"}
            or manifest["files"].get("evaluate_expanded_facts_v1.py") != BASE_EVALUATOR_SHA256
            or manifest["files"].get("supervise_expanded_facts_evaluation_v1.py")
            != BASE_SUPERVISOR_SHA256
            or any(sha(source / name) != expected
                   for name, expected in manifest["files"].items())):
        raise RuntimeError("frozen expanded-facts evaluation source differs")
    path = source / "evaluate_expanded_facts_v1.py"
    spec = importlib.util.spec_from_file_location("expanded_facts_development_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen expanded-facts evaluator")
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("imported expanded-facts evaluator path differs")
    return module


def verify_independent_development_audit(root: Path) -> dict[str, Any]:
    path = root / BASE_OUTPUT_NAME / "independent-development-validation.json"
    if sha(path) != INDEPENDENT_DEVELOPMENT_SHA256:
        raise RuntimeError("independent accepted-development audit differs")
    value = read(path)
    gates = value.get("acceptance_gates")
    if (value.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or value.get("campaign") != BASE_OUTPUT_NAME
            or value.get("protocol_valid") is not True
            or value.get("scientific_acceptance_passed") is not True
            or not isinstance(gates, dict) or len(gates) != ACCEPTANCE_GATE_COUNT
            or any(item is not True for item in gates.values())):
        raise RuntimeError("independent accepted-development audit contract differs")
    return value


def verify_completed_cpu_audits(root: Path) -> dict[str, Any]:
    actual = {name: sha(root / name) for name in CPU_AUDIT_SHA256}
    if actual != CPU_AUDIT_SHA256:
        raise RuntimeError("completed expanded-facts CPU audit bytes differ")
    base = root / BASE_OUTPUT_NAME / "audits-v1"
    tokenizer = read(base / "development-tokenizer-audit.json")
    checkpoint = read(base / "checkpoint-hash-validation.json")
    completed = read(base / "completed-cpu-audits.json")
    decode = read(base / "generated-token-decode-audit.json")
    expected_schemas = {
        id(tokenizer): "scale72-expanded-facts-development-tokenizer-audit/v1",
        id(checkpoint): "scale72-expanded-facts-checkpoint-hash-validation/v1",
        id(completed): "scale72-expanded-facts-completed-cpu-audits/v1",
        id(decode): "scale72-expanded-facts-generated-token-decode-audit/v1",
    }
    for value in (tokenizer, checkpoint, completed, decode):
        if (value.get("schema_version") != expected_schemas[id(value)]
                or value.get("campaign") != BASE_OUTPUT_NAME
                or value.get("validation_passed") is not True
                or value.get("cpu_only") is not True):
            raise RuntimeError("completed expanded-facts CPU audit contract differs")
    if (tokenizer.get("final_data_bytes_read") is not False
            or completed.get("final_data_bytes_read") is not False
            or completed.get("final_completed") is not False
            or completed.get("final_supervisor_sha256") is not None
            or decode.get("final_data_bytes_read") is not False
            or decode.get("final_completed") is not False
            or decode.get("final_supervisor_sha256") is not None
            or completed.get("tokenizer_audit_sha256") != sha(
            base / "development-tokenizer-audit.json")
            or completed.get("checkpoint_hash_audit_sha256") != sha(
                base / "checkpoint-hash-validation.json")
            or decode.get("artifact_sha256", {}).get("completed_cpu_audits") != sha(
                base / "completed-cpu-audits.json")):
        raise RuntimeError("completed expanded-facts CPU audit chain differs")
    return {"proof_sha256": actual, "completed": completed, "decode": decode}


def pinned_admission_hashes(root: Path) -> dict[str, Any]:
    checkpoint_dir = root / "expanded-facts-v1/train/checkpoints"
    values = {
        "development_source_manifest": sha(root / BASE_SOURCE_NAME / "deployment-manifest.json"),
        "development_evaluator": sha(root / BASE_SOURCE_NAME / "evaluate_expanded_facts_v1.py"),
        "development_supervisor": sha(
            root / BASE_SOURCE_NAME / "supervise_expanded_facts_evaluation_v1.py"),
        "independent_development": sha(
            root / BASE_OUTPUT_NAME / "independent-development-validation.json"),
        "development_accepted": sha(root / BASE_OUTPUT_NAME / "development/ACCEPTED.json"),
        "development_done": sha(root / BASE_OUTPUT_NAME / "development/DONE.json"),
        "development_selection": sha(root / BASE_OUTPUT_NAME / "development/selection.json"),
        "development_provenance": sha(root / BASE_OUTPUT_NAME / "provenance.json"),
        "training_config": sha(root / "expanded-facts-v1/config.json"),
        "training_done": sha(root / "expanded-facts-v1/train/DONE.json"),
        "checkpoints": {name: sha(checkpoint_dir / name) for name in TRAINING_CHECKPOINT_SHA256},
        "completed_cpu_audits": {name: sha(root / name) for name in CPU_AUDIT_SHA256},
    }
    expected = {
        "development_source_manifest": BASE_MANIFEST_SHA256,
        "development_evaluator": BASE_EVALUATOR_SHA256,
        "development_supervisor": BASE_SUPERVISOR_SHA256,
        "independent_development": INDEPENDENT_DEVELOPMENT_SHA256,
        "training_config": TRAINING_CONFIG_SHA256,
        "training_done": TRAINING_DONE_SHA256,
        "checkpoints": TRAINING_CHECKPOINT_SHA256,
        "completed_cpu_audits": CPU_AUDIT_SHA256,
    }
    if any(values[name] != expected_value for name, expected_value in expected.items()):
        raise RuntimeError("fresh-final pinned admission metadata differs")
    return values


def recheck_pinned_admission(root: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Rehash only public/pinned metadata after final; do not repeat private preparation."""
    require_pins()
    actual = pinned_admission_hashes(root)
    if actual != expected:
        raise RuntimeError("fresh-final admission metadata changed during evaluation")
    return actual


def stable_placement(value: dict[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(value))
    devices = normalized.get("cuda_devices")
    if isinstance(devices, list):
        for device in devices:
            if isinstance(device, dict):
                device.pop("free_bytes", None)
    return normalized


def verify_runtime_binding(runtime: Any, placement: dict[str, Any], numerical: dict[str, Any],
                           development_provenance: dict[str, Any]) -> dict[str, Any]:
    expected_placement = stable_placement(development_provenance.get("placement", {}))
    actual_placement = stable_placement(placement)
    expected_numerical = development_provenance.get("numerical_policy")
    layers = actual_placement.get("target_layer_devices")
    devices = actual_placement.get("cuda_devices")
    if (actual_placement != expected_placement
            or numerical != expected_numerical
            or not isinstance(layers, list) or len(layers) != 80
            or actual_placement.get("mapper_devices") != ["cuda:0"]
            or actual_placement.get("source_input_device") != "cuda:0"
            or not isinstance(devices, list) or len(devices) != 4
            or len({item.get("uuid") for item in devices if isinstance(item, dict)}) != 4
            or str(getattr(runtime.source, "dtype", "")).removeprefix("torch.") != "bfloat16"
            or str(getattr(runtime.target, "dtype", "")).removeprefix("torch.") != "bfloat16"):
        raise RuntimeError("fresh-final runtime placement or numerical policy differs from development")
    return {"placement": actual_placement, "numerical_policy": numerical,
            "model_dtype": {"source": "bfloat16", "target": "bfloat16"}}


def verify_final_inputs(root: Path) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify immutable metadata and selected checkpoint without reading final data."""
    require_pins()
    base = _load_base(root)
    independent = verify_independent_development_audit(root)
    cpu = verify_completed_cpu_audits(root)
    accepted, selection = base.verify_final_admission(root, root / BASE_OUTPUT_NAME)
    checkpoints = [root / "expanded-facts-v1/train/checkpoints" / name
                   for name in TRAINING_CHECKPOINT_SHA256]
    checkpoint = root / "expanded-facts-v1/train/checkpoints" / SELECTED_CHECKPOINT
    if (type(selection.get("step")) is not int or selection.get("step") != 512
            or Path(selection.get("checkpoint", "")) != checkpoint
            or selection.get("checkpoint_sha256") != SELECTED_CHECKPOINT_SHA256
            or checkpoint not in checkpoints or sha(checkpoint) != SELECTED_CHECKPOINT_SHA256
            or accepted.get("selection") != selection):
        raise RuntimeError("fresh-final selected checkpoint differs from accepted development")
    config = read(root / "expanded-facts-v1/config.json")
    pinned = pinned_admission_hashes(root)
    development_provenance = read(root / BASE_OUTPUT_NAME / "provenance.json")
    lineage = {
        "base_evaluation_source_manifest_sha256": BASE_MANIFEST_SHA256,
        "independent_development_validation_sha256": INDEPENDENT_DEVELOPMENT_SHA256,
        "completed_cpu_audit_sha256": cpu["proof_sha256"],
        "development_accepted_sha256": sha(
            root / BASE_OUTPUT_NAME / "development/ACCEPTED.json"),
        "selected_checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
        "verified_training": {
            "candidate": config.get("candidate"), "config_sha256": TRAINING_CONFIG_SHA256,
            "train_done_sha256": TRAINING_DONE_SHA256,
            "checkpoint_sha256": TRAINING_CHECKPOINT_SHA256,
        },
        "pinned_admission_sha256": pinned,
        "development_runtime_binding": {
            "placement": stable_placement(development_provenance.get("placement", {})),
            "numerical_policy": development_provenance.get("numerical_policy"),
        },
        "final_data_read_during_admission": False,
        "independent_acceptance_gate_count": len(independent["acceptance_gates"]),
    }
    return base, config, selection, lineage


def bind_fresh_final_cases(root: Path, base: Any, config: dict[str, Any]) -> tuple[Any, list[Any], str]:
    """Open the disclosed final set. Call only after ``verify_final_inputs`` succeeds."""
    args = base._args(config, root / base.PARENT)
    final_path = args.output / "data/final.json"
    adoption = read(root / base.PARENT / "adoption.json")
    expected = adoption.get("inherited_artifacts", {}).get("data/final.json")
    actual = sha(final_path)
    if not isinstance(expected, str) or len(expected) != 64 or actual != expected:
        raise RuntimeError("fresh final dataset differs from disclosed frozen artifact")
    scale72, _, _ = base.production(root)
    cases = scale72._load_cases(final_path)
    if not isinstance(cases, list) or len(cases) != EXPECTED_CASES:
        raise RuntimeError("fresh final case count differs")
    return args, cases, actual


def run_final(root: Path, output: Path) -> int:
    if output != root / OUTPUT_NAME or output.exists():
        raise FileExistsError("fresh-final output is not a fresh canonical directory")
    inherited_lock_fd(root)
    base, config, selection, lineage = verify_final_inputs(root)
    args, cases, cases_sha = bind_fresh_final_cases(root, base, config)
    output.mkdir()
    final_dir = output / "final"
    final_dir.mkdir()
    scale72, _, sparse_module = base.production(root)
    import torch

    numerical = base._configure(torch, int(config["seed"]))
    state = base._load_checkpoint(torch, Path(selection["checkpoint"]), 512, config)
    runtime = scale72._load_runtime(args, state)
    placement = scale72._runtime_placement(runtime)
    runtime_binding = verify_runtime_binding(
        runtime, placement, numerical, read(root / BASE_OUTPUT_NAME / "provenance.json"))
    scale72._run_unrecorded_8k_warmup(runtime, args, final_dir / "warmup-8k.json")
    dense, sparse, dense_runtime, sparse_runtime = scale72._optimized_pair(runtime, args)
    try:
        summary = sparse_module.run_paired_rows(
            dense, sparse, cases, final_dir / "rows.jsonl", stage="fresh_final",
            checkpoint_sha256=SELECTED_CHECKPOINT_SHA256, repeats=3,
            include_controls=True,
            progress=lambda completed, total: base.event(
                output, "fresh_final", completed=completed, total=total),
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    write_new(final_dir / "summary.json", summary)
    raw_rows = rows(final_dir / "rows.jsonl")
    gates = scale72._development_acceptance(summary, raw_rows)
    base._require_acceptance_gates(gates)
    if len(raw_rows) != EXPECTED_ROWS:
        raise RuntimeError("fresh-final paired-row count differs")
    write_new(output / "provenance.json", {
        "schema_version": "scale72-expanded-facts-fresh-final-provenance/v1",
        **lineage, "final_data_sha256": cases_sha, "final_data_read_after_admission": True,
        "selected_checkpoint": SELECTED_CHECKPOINT, **runtime_binding,
        "no_tuning_or_retry": True, "final_cases_copied": False,
    })
    write_new(final_dir / "DONE.json", {
        "schema_version": "scale72-expanded-facts-fresh-final/v1",
        "status": "complete", "exit_code": 0, "evaluation_completed": True,
        "quality_passed": all(gates.values()), "quality_gates": gates,
        "failed_quality_gates": sorted(name for name, passed in gates.items() if not passed),
        "raw_rows": len(raw_rows), "cases": len(cases), "selected_step": 512,
        "checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
        "artifact_sha256": {
            "rows": sha(final_dir / "rows.jsonl"),
            "summary": sha(final_dir / "summary.json"),
            "warmup": sha(final_dir / "warmup-8k.json"),
            "provenance": sha(output / "provenance.json"),
            "final_data": cases_sha,
        },
        "quality_scope": "synthetic eight-record recall; no general-language capability claim",
        "selection_or_tuning_on_final": False,
    })
    del runtime, state
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--stage", choices=("final",), required=True)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    if root != ROOT or output != root / OUTPUT_NAME:
        raise ValueError("unexpected fresh-final root or output")
    return run_final(root, output)


if __name__ == "__main__":
    raise SystemExit(main())
