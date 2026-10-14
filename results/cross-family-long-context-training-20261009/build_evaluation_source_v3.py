#!/usr/bin/env python3
"""Build the immutable, public-text-only evaluation source bundle.

The training template is an immutable byte donor.  This builder adds only the
explicitly reviewed evaluation source closure, replaces its source manifest,
without importing the source or launching an extra CPU-only process.
It never discovers files by glob when constructing the payload.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
TEMPLATE_PATH = HERE / "direct-training-v5-deployment.json"
DONOR_MANIFEST_SHA256 = "a22129acdc5b4a61d81836d20cebccb0c166cb71ba4b3e4dccb0853965ff617c"
NAMESPACE = "evaluation-src-v3"
MANIFEST_NAME = "source-manifest.json"
TEXT_SUFFIXES = {".json", ".md", ".py"}

# This is deliberately explicit.  Adding a new local import makes the closure
# checker fail until the reviewed filename is added here.
EVALUATOR_FILES = (
    "EVALUATION-CASE-POLICY-v1.json",
    "admit_evaluation_cases_v1.py",
    "admit_evaluation_cases_v3.py",
    "admit_training_checkpoints_v4.py",
    "attention_recompute_v1.py",
    "audit_evaluation_stage_v3.py",
    "audit_evaluation_v1.py",
    "audit_evaluation_v2.py",
    "audit_evaluation_v3.py",
    "audit_evaluation_v4.py",
    "audit_final_evaluation_stage_v3.py",
    "canonical_mapper.py",
    "canonical_qualification_runner.py",
    "canonical_qualification_runner_v2.py",
    "canonical_qualification_runner_v3.py",
    "diagnose_sdpa_checkpoint_v1.py",
    "evaluation_host_admission_v3.py",
    "evaluation_rows_v2.py",
    "evaluation_rows_v3.py",
    "execute_evaluation_stage_v3.py",
    "final_evaluation_gate_v2.py",
    "gpu_lease_supervisor.py",
    "gpu_parity_diagnostic.py",
    "gpu_parity_smoke.py",
    "long_context_evaluation_adapter.py",
    "long_context_evaluation_adapter_v2.py",
    "long_context_evaluation_adapter_v3.py",
    "long_context_evaluation_adapter_v4.py",
    "long_context_runtime.py",
    "long_context_runtime_v2.py",
    "long_context_runtime_v3.py",
    "long_context_runtime_v6.py",
    "long_context_runtime_v7.py",
    "materialize_admitted_evaluation_v3.py",
    "materialize_admitted_evaluation_v5.py",
    "numerical_qualification_runner.py",
    "prepare_campaign.py",
    "prepare_cases.py",
    "prepare_evaluation_cases_v1.py",
    "run_evaluation_campaign_v3.py",
    "run_evaluation_v1.py",
    "run_final_evaluation_v3.py",
    "run_public_capacity.py",
    "run_public_capacity_v2.py",
    "run_public_capacity_v3.py",
    "run_public_capacity_v7.py",
    "run_public_capacity_v8.py",
    "run_public_capacity_v9.py",
    "run_training.py",
    "run_training_v9.py",
    "streamed_mapper.py",
    "verify_vjp_qualification_v1.py",
    "verify_vjp_qualification_v2.py",
    "vjp_qualification_runner_v1.py",
)


class BuildError(ValueError):
    """The source bundle is not the reviewed immutable text closure."""


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or str(path) != name or ".." in path.parts
            or "." in path.parts or any(not part for part in path.parts)):
        raise BuildError(f"non-canonical payload path: {name!r}")
    return path


def _text_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"reviewed source must be a regular non-symlink: {path.name}")
    if path.suffix not in TEXT_SUFFIXES:
        raise BuildError(f"non-text suffix in reviewed source: {path.name}")
    data = path.read_bytes()
    if b"\x00" in data:
        raise BuildError(f"NUL byte in reviewed source: {path.name}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BuildError(f"non-UTF-8 reviewed source: {path.name}") from error


def _object(data: bytes, *, name: str) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise BuildError(f"duplicate JSON path/key in {name}: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BuildError(f"invalid JSON in {name}") from error
    if not isinstance(value, dict):
        raise BuildError(f"{name} must be a JSON object")
    return value


def load_template(path: Path = TEMPLATE_PATH) -> dict[str, Any]:
    """Read only the reviewed public-text resolved source9 donor."""
    if path.is_symlink() or not path.is_file():
        raise BuildError("direct training donor must be a regular non-symlink")
    value = _object(path.read_bytes(), name="direct training donor")
    if (value.get("schema") != "direct-long-context-training-deployment/v5"
            or value.get("root") != "/home/ubuntu/cross-family-long-context-training-20261009"):
        raise BuildError("direct training donor identity differs")
    files = value.get("files")
    if (not isinstance(files, dict) or MANIFEST_NAME not in files
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())):
        raise BuildError("direct training donor inventory differs")
    for name in files:
        _relative(name)
    manifest_text = files[MANIFEST_NAME]
    if (sha_bytes(manifest_text.encode()) != DONOR_MANIFEST_SHA256
            or value.get("source_manifest_sha256") != DONOR_MANIFEST_SHA256):
        raise BuildError("resolved source9 manifest pin differs")
    manifest = _object(manifest_text.encode(), name="resolved source9 manifest")
    expected = {name: sha_bytes(text.encode()) for name, text in files.items() if name != MANIFEST_NAME}
    if (set(manifest) != {"files", "version", "template_manifest_sha256", "capacity_done_sha256"}
            or manifest["version"] != "training-src-v9-resolved" or manifest["files"] != expected
            or manifest["template_manifest_sha256"] != "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
            or manifest["capacity_done_sha256"] != "5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b"):
        raise BuildError("resolved source9 donor differs")
    return value


def verify_leaf_pins(files: Mapping[str, str]) -> None:
    """Inspect literals only; do not import sources or launch a CPU preflight."""
    required = {
        "evaluation_host_admission_v3.py": {
            "CHECKPOINT_ADMITTER_SHA256": "admit_training_checkpoints_v4.py", "TRAINER_SHA256": "run_training_v9.py"},
        "admit_evaluation_cases_v3.py": {"FINAL_GATE_SHA256": "final_evaluation_gate_v2.py"},
        "materialize_admitted_evaluation_v5.py": {"ADMITTER_SHA256": "admit_evaluation_cases_v3.py"},
        "admit_training_checkpoints_v4.py": {},
    }
    for filename, bindings in required.items():
        literals: dict[str, Any] = {}
        for node in ast.parse(files[filename], filename=filename).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name, value = node.targets[0].id, node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name, value = node.target.id, node.value
            else:
                continue
            if isinstance(value, ast.Constant):
                literals[name] = value.value
                if name.endswith("_SHA256") and value.value is None:
                    raise BuildError(f"unresolved source admission pin: {filename}:{name}")
        for name, dependency in bindings.items():
            if literals.get(name) != sha_bytes(files[dependency].encode()):
                raise BuildError(f"bound dependency differs: {filename}:{name}")


def _local_imports(text: str, *, filename: str) -> set[str]:
    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError as error:
        raise BuildError(f"invalid Python source: {filename}") from error
    result: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            result.add(node.module.split(".", 1)[0])
    return result


def verify_explicit_local_closure(files: Mapping[str, str], *, local_directory: Path = HERE) -> None:
    local_modules = {path.stem for path in local_directory.iterdir()
                     if path.is_file() and not path.is_symlink() and path.suffix == ".py"}
    packaged_modules = {PurePosixPath(name).stem for name in files if "/" not in name and name.endswith(".py")}
    missing: dict[str, list[str]] = {}
    for name in EVALUATOR_FILES:
        if not name.endswith(".py"):
            continue
        imports = _local_imports(files[name], filename=name)
        absent = sorted((imports & local_modules) - packaged_modules)
        if absent:
            missing[name] = absent
    if missing:
        raise BuildError(f"explicit evaluator local-import closure is incomplete: {missing}")


def build_payload(*, template_path: Path = TEMPLATE_PATH, local_directory: Path = HERE) -> dict[str, Any]:
    template = load_template(template_path)
    template_files = dict(template["files"])
    template_files.pop(MANIFEST_NAME)
    files = dict(template_files)
    for name in EVALUATOR_FILES:
        _relative(name)
        text = _text_file(local_directory / name)
        previous = files.get(name)
        if previous is not None and previous != text:
            raise BuildError(f"conflicting duplicate source path: {name}")
        files[name] = text
    verify_explicit_local_closure(files, local_directory=local_directory)
    verify_leaf_pins(files)
    manifest = {"files": {name: sha_bytes(text.encode()) for name, text in sorted(files.items())},
                "version": NAMESPACE}
    manifest_text = canonical_bytes(manifest).decode()
    files[MANIFEST_NAME] = manifest_text
    return {"files": dict(sorted(files.items())), "namespace": NAMESPACE, "root": template["root"],
            "source_manifest_sha256": sha_bytes(manifest_text.encode())}


def write_payload(path: Path, payload: Mapping[str, Any]) -> str:
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise BuildError("new payload path with existing parent is required")
    data = canonical_bytes(payload)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
    return sha_bytes(data)


def extract_payload(payload: Mapping[str, Any], destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise BuildError("new extraction directory is required")
    files = payload.get("files")
    if not isinstance(files, dict):
        raise BuildError("payload files inventory differs")
    destination.mkdir(mode=0o700)
    for name, text in files.items():
        relative = _relative(name)
        if not isinstance(text, str):
            raise BuildError("payload contains non-text content")
        path = destination.joinpath(*relative.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH)
    args = parser.parse_args()
    payload = build_payload(template_path=args.template)
    digest = write_payload(args.output, payload)
    print(json.dumps({"status": "built", "namespace": NAMESPACE, "files": len(payload["files"]),
                      "payload_sha256": digest, "source_manifest_sha256": payload["source_manifest_sha256"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
