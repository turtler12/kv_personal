"""Seal an isolated retry with one manifest-check repair and unchanged science."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "candidate-v2"
OUTPUT = ROOT / "initialization-retry-v1"
OLD_REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-phi-multisource-receiver-v1"
NEW_REMOTE = OLD_REMOTE + "-initialization-retry-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, destination: str | None = None) -> dict:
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
    protocol_path = ORIGINAL / "protocol-gh200-v1.json"
    assert sha(protocol_path) == "e4fe6b0873004d72d38d6cc1a50c39809643c64e82b52742ad1dbe8771195681"
    original_manifest = json.loads((ORIGINAL / "upload-manifest-v1.json").read_text())
    failed = ORIGINAL / "retrieved-v1/gh200"
    assert json.loads((failed / "exit.json").read_text())["returncode"] == 1
    assert json.loads((failed / "run-v1/FAILED.json").read_text())["error"] == "'selected'"
    cleanup = json.loads((failed / "run-v1/recipient/training/multisource/cleanup.json").read_text())
    assert cleanup == {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    assert not list(failed.rglob("updates.jsonl"))
    assert not list(failed.rglob("measurements.jsonl"))
    for name, record in original_manifest["files"].items():
        assert binding(ORIGINAL / "upload-v1" / name, record["path"]) == record
    # The only scientific-code change removes the integer selection buffer from
    # a floating-tensor manifest comparison. Its exact mapping checks stay intact.
    original_driver = (ORIGINAL / "upload-v1/pilot_driver.py").read_text()
    repaired = (ROOT / "pilot_driver.py").read_text()
    before = 'for name in ("selected", "x_mean", "x_scale", "y_mean", "y_scale"):'
    after = (
        '# ``parameter_manifest`` includes the four floating normalization buffers,\n'
        '    # but deliberately omits the integral ``selected`` buffer.  The mapping is\n'
        '    # checked directly immediately before and after the CUDA transfer.\n'
        '    for name in ("x_mean", "x_scale", "y_mean", "y_scale"):'
    )
    assert original_driver.count(before) == 1
    assert repaired == original_driver.replace(before, after)
    OUTPUT.mkdir(exist_ok=False)
    stage = OUTPUT / "upload-v1"
    stage.mkdir()
    for name in original_manifest["files"]:
        shutil.copyfile(ORIGINAL / "upload-v1" / name, stage / name)
    assert repaired.count(OLD_REMOTE) == 1
    (stage / "pilot_driver.py").write_text(repaired.replace(OLD_REMOTE, NEW_REMOTE))
    protocol = relocate(json.loads(protocol_path.read_text()))
    driver_keys = [key for key, value in protocol["code"].items()
                   if Path(value["path"]).name == "pilot_driver.py"]
    assert len(driver_keys) == 1
    key = driver_keys[0]
    protocol["code"][key] = binding(stage / "pilot_driver.py", protocol["code"][key]["path"])
    serialized = json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    (stage / protocol_path.name).write_text(serialized)
    (OUTPUT / protocol_path.name).write_text(serialized)
    files = {path.name: binding(path, NEW_REMOTE + "/code-v1/" + path.name)
             for path in sorted(stage.iterdir())}
    changed = [name for name in files if files[name]["sha256"] != original_manifest["files"][name]["sha256"]]
    assert changed == ["pilot_driver.py", "protocol-gh200-v1.json"]
    manifest = {**original_manifest, "remote_directory": NEW_REMOTE + "/code-v1", "files": files}
    (OUTPUT / "upload-manifest-v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tarfile.open(OUTPUT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    operator = (ROOT / "operate.py").read_text()
    assert operator.count(OLD_REMOTE) == 1
    (OUTPUT / "operate.py").write_text(operator.replace(OLD_REMOTE, NEW_REMOTE))
    evidence = {"schema": "multisource-initialization-retry-delta/v1",
                "original_protocol": binding(protocol_path),
                "original_failure": binding(failed / "run-v1/FAILED.json"),
                "original_exit": binding(failed / "exit.json"),
                "original_cleanup": binding(failed / "run-v1/recipient/training/multisource/cleanup.json"),
                "protocol": binding(OUTPUT / protocol_path.name),
                "archive": binding(OUTPUT / "code-config-data-v1.tar.gz"),
                "manifest": binding(OUTPUT / "upload-manifest-v1.json"),
                "operator": binding(OUTPUT / "operate.py"),
                "changed_members": changed, "byte_identical_members": len(files) - len(changed),
                "training_or_dev_previously_started": False,
                "data_seeds_maps_budgets_controls_quality_gates_unchanged": True,
                "capture_policy": "Original unchanged source stage: reuse 2048 TRAIN; independently recapture the same 64 DEV prefixes. No duplicate running job.",
                "gpu_started": False, "quality_certified": False}
    (OUTPUT / "delta-evidence-v1.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    main()
