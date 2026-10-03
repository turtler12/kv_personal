"""Build an isolated evaluation retry without changing endpoints or quality gates."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "receiver-spec-retry-v1"
OLD_REMOTE = "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-eval-recovery-v1"
NEW_REMOTE = OLD_REMOTE + "-receiver-spec-retry-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, destination: str | None = None) -> dict[str, Any]:
    return {"path": destination or str(path), "bytes": path.stat().st_size,
            "sha256": sha(path)}


def relocate(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(OLD_REMOTE + "/"):
        return NEW_REMOTE + value[len(OLD_REMOTE):]
    if isinstance(value, list):
        return [relocate(item) for item in value]
    if isinstance(value, dict):
        return {key: relocate(item) for key, item in value.items()}
    return value


def main() -> None:
    old_protocol = ROOT / "protocol-h100-v1.json"
    assert sha(old_protocol) == "ecb60eedc055e34e20f1f11ce25de1a3f7342feedda610e3ae43b78e263632d1"
    original_manifest = json.loads((ROOT / "upload-manifest-v1.json").read_text())
    failed = ROOT / "retrieved-v1/h100"
    assert json.loads((failed / "exit.json").read_text())["returncode"] == 1
    assert json.loads((failed / "run-v1/FAILED.json").read_text())["error"] == "frozen model specification changed"
    assert json.loads((failed / "run-v1/recipient/cleanup.json").read_text()) == {
        "allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    assert not list(failed.rglob("measurements.jsonl"))
    for name, record in original_manifest["files"].items():
        assert binding(ROOT / "upload-v1" / name, record["path"]) == record
    original = (ROOT / "upload-v1/recovery_driver.py").read_text()
    repaired = (ROOT / "recovery_driver.py").read_text()
    before = "runtime = selected_layer_training.build_bf16_runtime(\n        manifest,"
    after = 'runtime = selected_layer_training.build_bf16_runtime(\n        manifest["models"]["granite"],'
    assert original.count(before) == 1
    assert repaired == original.replace(before, after)
    assert repaired.count(OLD_REMOTE) == 1
    OUTPUT.mkdir(exist_ok=False)
    stage = OUTPUT / "upload-v1"
    stage.mkdir()
    for name in original_manifest["files"]:
        shutil.copyfile(ROOT / "upload-v1" / name, stage / name)
    (stage / "recovery_driver.py").write_text(repaired.replace(OLD_REMOTE, NEW_REMOTE))
    protocol = relocate(json.loads(old_protocol.read_text()))
    protocol["code"]["driver"] = binding(stage / "recovery_driver.py", protocol["code"]["driver"]["path"])
    raw = json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    (OUTPUT / old_protocol.name).write_text(raw)
    (stage / old_protocol.name).write_text(raw)
    files = {name: binding(stage / name, NEW_REMOTE + "/code-v1/" + name)
             for name in sorted(original_manifest["files"])}
    changed = [name for name in files
               if files[name]["sha256"] != original_manifest["files"][name]["sha256"]]
    assert changed == ["protocol-h100-v1.json", "recovery_driver.py"]
    manifest = {**original_manifest, "remote_directory": NEW_REMOTE + "/code-v1", "files": files}
    (OUTPUT / "upload-manifest-v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tarfile.open(OUTPUT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for name in files:
            archive.add(stage / name, arcname=name, recursive=False)
    operator = (ROOT / "operate_recovery.py").read_text()
    assert operator.count(OLD_REMOTE) == 1
    (OUTPUT / "operate_recovery.py").write_text(operator.replace(OLD_REMOTE, NEW_REMOTE))
    # The physical verifier is local-only; update its exact retry identity while
    # retaining the original trained-run and physical-closure bindings.
    verifier = (ROOT / "verify_recovery_completion.py").read_text()
    replacements = {
        OLD_REMOTE: NEW_REMOTE,
        sha(old_protocol): sha(OUTPUT / old_protocol.name),
        sha(ROOT / "upload-manifest-v1.json"): sha(OUTPUT / "upload-manifest-v1.json"),
        sha(ROOT / "code-config-data-v1.tar.gz"): sha(OUTPUT / "code-config-data-v1.tar.gz"),
    }
    for before_text, after_text in replacements.items():
        assert verifier.count(before_text) == 1
        verifier = verifier.replace(before_text, after_text)
    (OUTPUT / "verify_recovery_completion.py").write_text(verifier)
    evidence = {
        "schema": "h100-receiver-spec-retry-delta/v1",
        "original_recovery_protocol": binding(old_protocol),
        "original_failure": binding(failed / "run-v1/FAILED.json"),
        "original_exit": binding(failed / "exit.json"),
        "original_cleanup": binding(failed / "run-v1/recipient/cleanup.json"),
        "protocol": binding(OUTPUT / old_protocol.name),
        "archive": binding(OUTPUT / "code-config-data-v1.tar.gz"),
        "manifest": binding(OUTPUT / "upload-manifest-v1.json"),
        "operator": binding(OUTPUT / "operate_recovery.py"),
        "completion_verifier": binding(OUTPUT / "verify_recovery_completion.py"),
        "changed_members": changed, "byte_identical_members": len(files) - len(changed),
        "checkpoint_data_native_domain_controls_quality_gates_unchanged": True,
        "earlier_recovery_failed_before_model_load_and_dev": True,
        "training_performed": False, "capture_performed": False,
        "gpu_started": False, "quality_certified": False,
    }
    (OUTPUT / "delta-evidence-v1.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    main()
