from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
OLD_ROOT = "evaluation-native-shape-retry-v1"
NEW_ROOT = "evaluation-manifest-device-retry-v1"
FIT_SEEDED = (
    HERE.parent
    / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/training/adapter-seeded-untrained.json"
)
FIT_INITIALIZED = FIT_SEEDED.with_name("adapter-initialized-start.json")


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


collector = _load(
    "collect_evaluation_manifest_device_retry_tested",
    HERE / "collect_evaluation_manifest_device_retry.py",
)
fixture_helpers = _load(
    "evaluation_manifest_device_fixture_helpers",
    HERE / "test_collect_evaluation_v2.py",
)


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"path": str(path), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _write(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return _binding(path)


def _device_manifest(value: dict[str, Any], device: str) -> dict[str, Any]:
    body = {
        "tensor_count": value["tensor_count"],
        "finite": value["finite"],
        "tensors": [row | {"device": device} for row in value["tensors"]],
    }
    return body | {"manifest_sha256": _canonical(body)}


def _rebind_fixture(root: Path, cpu_manifest: dict[str, Any]) -> None:
    parent = root / "attempt-v1"
    run = parent / "run-v1"
    code = root / "code-v1"
    cuda_manifest = _device_manifest(cpu_manifest, "cuda")

    metadata_path = root.parent / "seeded_untrained_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["adapter_manifest"] = cpu_manifest
    metadata_binding = _write(metadata_path, metadata)

    config_path = code / "protocol-h100-v1.json"
    config = json.loads(config_path.read_text())
    config["seeded_untrained_metadata"] = metadata_binding
    config_binding = _write(config_path, config)
    config_sha = config_binding["sha256"]

    for name in ("dispatch.json", "monitor-launch.json", "launch.json", "exit.json"):
        path = parent / name
        value = json.loads(path.read_text())
        value["config_sha256"] = config_sha
        _write(path, value)
    run_marker = run / "RUN.json"
    run_value = json.loads(run_marker.read_text())
    run_value["config_sha256"] = config_sha
    _write(run_marker, run_value)

    before = run / "evaluation/seeded-untrained-before.json"
    after = run / "evaluation/seeded-untrained-after.json"
    before_binding = _write(before, cuda_manifest)
    after_binding = _write(after, cuda_manifest)

    refs_path = run / "native/references.json"
    refs = json.loads(refs_path.read_text())
    for row in refs["records"]:
        row["shape"] = [1, 64, 49159]
    refs_binding = _write(refs_path, refs)
    freeze_path = run / "native/NATIVE-REFERENCES-FROZEN.json"
    freeze = json.loads(freeze_path.read_text())
    freeze["manifest"] = refs_binding
    freeze_binding = _write(freeze_path, freeze)

    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result.update(
        config_sha256=config_sha,
        seeded_untrained_before=before_binding,
        seeded_untrained_after=after_binding,
        native_references=refs_binding,
        native_references_frozen=freeze_binding,
    )
    result_binding = _write(result_path, result)
    work_path = run / "WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["config_sha256"] = config_sha
    work["result"] = result_binding
    _write(work_path, work)


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, str], dict[str, Any]]:
    fixture_helpers.collector = collector
    root, installed = fixture_helpers._remote_fixture(tmp_path)
    accepted = json.loads(FIT_SEEDED.read_text())["adapter_manifest"]
    _rebind_fixture(root, accepted)
    return root, installed, accepted


def _remote_command(root: Path, fixture_root: Path, installed: dict[str, str]) -> list[str]:
    remote_parent = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-manifest-device-retry-v1/attempt-v1"
    )
    source = collector.REMOTE_CHECK.replace(
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)",
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True);raise SystemExit(0)",
    ).replace(
        "raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}",
        "owners={CUDA['protected_pid']}",
    ).replace(remote_parent, str(root / "attempt-v1")).replace(
        "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        str(fixture_root / "lock"),
    ).replace(
        "'device':64769,'inode':30718008",
        f"'device':{(fixture_root / 'lock').stat().st_dev},'inode':{(fixture_root / 'lock').stat().st_ino}",
    )
    return [sys.executable, "-c", source, str(root), json.dumps(installed)]


def _rebind_runtime_seeded(root: Path, manifest: dict[str, Any]) -> None:
    run = root / "attempt-v1/run-v1"
    before = run / "evaluation/seeded-untrained-before.json"
    after = run / "evaluation/seeded-untrained-after.json"
    before_binding = _write(before, manifest)
    after_binding = _write(after, manifest)
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result["seeded_untrained_before"] = before_binding
    result["seeded_untrained_after"] = after_binding
    result_binding = _write(result_path, result)
    work_path = run / "WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = result_binding
    _write(work_path, work)


def test_support_files_have_only_authorized_root_import_and_manifest_deltas() -> None:
    launcher = (HERE / "launch_evaluation_native_shape_retry.py").read_text()
    assert (HERE / "launch_evaluation_manifest_device_retry.py").read_text() == launcher.replace(
        OLD_ROOT, NEW_ROOT
    )
    operator = (HERE / "operate_evaluation_native_shape_retry.py").read_text()
    assert (HERE / "operate_evaluation_manifest_device_retry.py").read_text() == operator.replace(
        OLD_ROOT, NEW_ROOT
    )
    source = (HERE / "collect_evaluation_native_shape_retry.py").read_text()
    source = source.replace(
        "import operate_evaluation_native_shape_retry as operate",
        "import operate_evaluation_manifest_device_retry as operate",
    )
    manifest = """def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label);body={k:value[k] for k in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body):raise RuntimeError(label+' changed')
"""
    content = """def manifest_content(value,label,device):
 manifest(value,label);rows=[]
 for row in value['tensors']:
  exact(row,{'name','shape','dtype','device','finite','count','native_sha256'},label+' tensor')
  if row['device']!=device or row['finite'] is not True:raise RuntimeError(label+' device or finiteness changed')
  rows.append({k:row[k] for k in ('name','shape','dtype','finite','count','native_sha256')})
 return {'tensor_count':value['tensor_count'],'finite':value['finite'],'tensors':rows}
"""
    source = source.replace(manifest, manifest + content).replace(
        "untrained_before=read(run/'evaluation/seeded-untrained-before.json');untrained_after=read(run/'evaluation/seeded-untrained-after.json');manifest(untrained_before,'untrained before');manifest(untrained_after,'untrained after')\n"
        "if untrained_before!=untrained_after or untrained_before!=checkpoint_metadata['seeded_untrained'].get('adapter_manifest'):raise RuntimeError('seeded control changed')",
        "untrained_before=read(run/'evaluation/seeded-untrained-before.json');untrained_after=read(run/'evaluation/seeded-untrained-after.json');accepted_untrained=checkpoint_metadata['seeded_untrained'].get('adapter_manifest')\n"
        "if untrained_before!=untrained_after or manifest_content(untrained_before,'untrained before','cuda')!=manifest_content(accepted_untrained,'accepted untrained','cpu'):raise RuntimeError('seeded control changed')",
    )
    assert (HERE / "collect_evaluation_manifest_device_retry.py").read_text() == source


def test_actual_seeded_checkpoint_manifest_is_cpu_and_content_complete() -> None:
    manifest = json.loads(FIT_SEEDED.read_text())["adapter_manifest"]
    assert manifest["finite"] is True
    assert manifest["tensor_count"] == len(manifest["tensors"]) > 0
    assert {row["device"] for row in manifest["tensors"]} == {"cpu"}
    assert all(row["finite"] is True and len(row["native_sha256"]) == 64 for row in manifest["tensors"])
    initialized = json.loads(FIT_INITIALIZED.read_text())["adapter_manifest"]
    assert {row["device"] for row in initialized["tensors"]} == {"cuda"}


def test_remote_checker_accepts_cpu_checkpoint_and_identical_cuda_runtime_manifest(
    tmp_path: Path,
) -> None:
    root, installed, _ = _fixture(tmp_path)
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed), text=True, capture_output=True, check=False
    )
    assert observed.returncode == 0, observed.stderr


@pytest.mark.parametrize("mutation", ("cpu_runtime", "hash_drift", "nonfinite"))
def test_remote_checker_rejects_runtime_seeded_manifest_drift(
    tmp_path: Path, mutation: str
) -> None:
    root, installed, accepted = _fixture(tmp_path)
    runtime = _device_manifest(accepted, "cuda")
    if mutation == "cpu_runtime":
        runtime = _device_manifest(accepted, "cpu")
    elif mutation == "hash_drift":
        runtime["tensors"][0]["native_sha256"] = "0" * 64
        runtime["manifest_sha256"] = _canonical(
            {key: runtime[key] for key in ("tensor_count", "finite", "tensors")}
        )
    else:
        runtime["tensors"][0]["finite"] = False
        runtime["manifest_sha256"] = _canonical(
            {key: runtime[key] for key in ("tensor_count", "finite", "tensors")}
        )
    _rebind_runtime_seeded(root, runtime)
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed), text=True, capture_output=True, check=False
    )
    assert observed.returncode != 0
    assert "seeded control changed" in observed.stderr or "device or finiteness changed" in observed.stderr
