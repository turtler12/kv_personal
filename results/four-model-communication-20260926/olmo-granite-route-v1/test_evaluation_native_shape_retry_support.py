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
RETRY_V2 = "evaluation-readiness-retry-v2"
SHAPE_RETRY = "evaluation-native-shape-retry-v1"
FIT_NATIVE = (
    HERE.parent
    / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/initialization/native-logits.json"
)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


collector = _load(
    "collect_evaluation_native_shape_retry_tested",
    HERE / "collect_evaluation_native_shape_retry.py",
)
fixture_helpers = _load(
    "evaluation_native_shape_fixture_helpers",
    HERE / "test_collect_evaluation_v2.py",
)


def _binding(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"path": str(path), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _write(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return _binding(path)


def _rebind_native_shapes(root: Path, shape: list[int]) -> None:
    run = root / "attempt-v1/run-v1"
    refs_path = run / "native/references.json"
    refs = json.loads(refs_path.read_text())
    for row in refs["records"]:
        row["shape"] = shape
    refs_binding = _write(refs_path, refs)

    freeze_path = run / "native/NATIVE-REFERENCES-FROZEN.json"
    freeze = json.loads(freeze_path.read_text())
    freeze["manifest"] = refs_binding
    freeze_binding = _write(freeze_path, freeze)

    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result["native_references"] = refs_binding
    result["native_references_frozen"] = freeze_binding
    result_binding = _write(result_path, result)

    work_path = run / "WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = result_binding
    _write(work_path, work)


def _remote_command(root: Path, fixture_root: Path, installed: dict[str, str]) -> list[str]:
    remote_parent = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-native-shape-retry-v1/attempt-v1"
    )
    source = collector.REMOTE_CHECK.replace(
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)",
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True);raise SystemExit(0)",
    ).replace(
        "raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}",
        "owners={CUDA['protected_pid']}",
    ).replace(
        remote_parent,
        str(root / "attempt-v1"),
    ).replace(
        "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        str(fixture_root / "lock"),
    ).replace(
        "'device':64769,'inode':30718008",
        f"'device':{(fixture_root / 'lock').stat().st_dev},'inode':{(fixture_root / 'lock').stat().st_ino}",
    )
    return [sys.executable, "-c", source, str(root), json.dumps(installed)]


def _fixture(tmp_path: Path, shape: list[int]) -> tuple[Path, dict[str, str]]:
    fixture_helpers.collector = collector
    root, installed = fixture_helpers._remote_fixture(tmp_path)
    _rebind_native_shapes(root, shape)
    return root, installed


def test_support_files_have_only_the_authorized_root_and_import_deltas() -> None:
    launcher = (HERE / "launch_evaluation_readiness_retry_v2.py").read_text()
    expected_launcher = launcher.replace(RETRY_V2, SHAPE_RETRY)
    assert (HERE / "launch_evaluation_native_shape_retry.py").read_text() == expected_launcher

    operator = (HERE / "operate_evaluation_readiness_retry_v2.py").read_text()
    expected_operator = operator.replace(RETRY_V2, SHAPE_RETRY)
    assert (HERE / "operate_evaluation_native_shape_retry.py").read_text() == expected_operator

    source = (HERE / "collect_evaluation_readiness_retry_v2.py").read_text()
    expected_collector = source.replace(
        "import operate_evaluation_readiness_retry_v2 as operate",
        "import operate_evaluation_native_shape_retry as operate",
    ).replace(
        "not isinstance(row['shape'],list) or len(row['shape'])!=2 or row['shape'][0]!=64 or type(row['shape'][1]) is not int or row['shape'][1]<=0 or (native_width is not None and row['shape'][1]!=native_width)",
        "row['shape']!=[1,64,49159] or (native_width is not None and row['shape'][2]!=native_width)",
    ).replace("native_width=row['shape'][1]", "native_width=row['shape'][2]")
    assert (HERE / "collect_evaluation_native_shape_retry.py").read_text() == expected_collector


def test_actual_accepted_fit_native_reference_has_frozen_rank3_shape() -> None:
    payload = json.loads(FIT_NATIVE.read_text())
    assert len(payload) == 4
    assert {tuple(row["shape"]) for row in payload.values()} == {(1, 64, 49159)}
    assert {row["dtype"] for row in payload.values()} == {"torch.float32"}


def test_remote_checker_accepts_rank3_native_references(tmp_path: Path) -> None:
    root, installed = _fixture(tmp_path, [1, 64, 49159])
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed),
        text=True,
        capture_output=True,
        check=False,
    )
    assert observed.returncode == 0, observed.stderr


@pytest.mark.parametrize(
    "shape",
    ([64, 49159], [1, 63, 49159], [2, 64, 49159], [1, 64, 49158]),
)
def test_remote_checker_rejects_wrong_native_reference_shape(
    tmp_path: Path, shape: list[int]
) -> None:
    root, installed = _fixture(tmp_path, shape)
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed),
        text=True,
        capture_output=True,
        check=False,
    )
    assert observed.returncode != 0
    assert "native reference row changed" in observed.stderr

