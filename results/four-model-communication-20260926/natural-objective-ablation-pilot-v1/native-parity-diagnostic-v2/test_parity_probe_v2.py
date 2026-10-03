from __future__ import annotations
# pyright: reportMissingImports=false

import copy
import gc
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import weakref
from typing import Any

import pytest
import torch


ROOT = Path(__file__).resolve().parent
RESOURCE = ROOT.parent / "native-parity-diagnostic-v1/upload-v1/resource_guard.py"
spec = importlib.util.spec_from_file_location("resource_guard", RESOURCE)
assert spec is not None and spec.loader is not None
resource_guard = importlib.util.module_from_spec(spec)
sys.modules["resource_guard"] = resource_guard
spec.loader.exec_module(resource_guard)
probe_spec = importlib.util.spec_from_file_location("native_parity_probe_v2_under_test",
                                                    ROOT / "parity_probe.py")
assert probe_spec is not None and probe_spec.loader is not None
probe = importlib.util.module_from_spec(probe_spec)
sys.modules[probe_spec.name] = probe
probe_spec.loader.exec_module(probe)


def logits() -> tuple[Any, Any, list[int]]:
    torch.manual_seed(7)
    full = torch.randn(1, 64, 11, dtype=torch.float32)
    cached = full.clone()
    targets = [index % 11 for index in range(64)]
    return full, cached, targets


def record(full_hash: str, cached_hash: str, exact: bool) -> dict[str, Any]:
    return {"full_logits": {"tensor_sha256": full_hash},
            "cached_logits": {"tensor_sha256": cached_hash},
            "analysis": {"exact_argmax": exact}}


def test_analyze_pair_localizes_argmax_flip_and_top2_margin() -> None:
    full, cached, targets = logits()
    full[0, 9] = -5
    cached[0, 9] = -5
    full[0, 9, 2], full[0, 9, 3] = 1.0, 0.9999
    cached[0, 9, 2], cached[0, 9, 3] = 0.9999, 1.0
    result = probe.analyze_pair(full, cached, targets, torch)
    assert result["exact_argmax"] is False
    assert result["mismatching_token_positions"] == [9]
    position = result["positions"][9]
    assert position["full_top_ids"] == [2, 3]
    assert position["cached_top_ids"] == [3, 2]
    assert position["full_top2_margin"] == pytest.approx(0.0001, abs=1e-6)
    assert position["maximum_abs_logit_delta"] == pytest.approx(0.0001, abs=1e-6)


def test_classification_distinguishes_stable_nondeterministic_and_not_reproduced() -> None:
    stable = [record("a", "b", False) for _ in range(3)]
    assert probe.classify(stable) == "STABLE_PATH_DEPENDENT_NATIVE_PARITY_DRIFT"
    unstable = copy.deepcopy(stable)
    unstable[2]["cached_logits"]["tensor_sha256"] = "c"
    assert probe.classify(unstable) == "NONDETERMINISTIC_NATIVE_PARITY_DRIFT"
    passed = [record("a", "b", True) for _ in range(3)]
    assert probe.classify(passed) == "NATIVE_PARITY_FAILURE_NOT_REPRODUCED"


def test_classification_requires_exact_repeat_inventory() -> None:
    with pytest.raises(ValueError, match="repeat inventory"):
        probe.classify([record("a", "b", False)])


def test_stage_timeout_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        with probe.stage_timeout(0):
            pass


def test_runtime_controls_match_failed_ablation(monkeypatch: pytest.MonkeyPatch) -> None:
    state: dict[str, Any] = {"threads": 0, "precision": "", "deterministic": False}
    matmul = SimpleNamespace(allow_tf32=True, allow_fp16_reduced_precision_reduction=True,
                             allow_fp16_accumulation=True)
    cudnn = SimpleNamespace(allow_tf32=True, benchmark=True)
    cuda = SimpleNamespace(
        matmul=matmul,
        set_device=lambda index: state.update(device=index),
        get_device_properties=lambda _index: SimpleNamespace(total_memory=80 << 30),
        set_per_process_memory_fraction=lambda fraction, index: state.update(
            fraction=fraction, fraction_device=index),
    )
    fake = SimpleNamespace(
        __version__="2.7.0", version=SimpleNamespace(cuda="12.8"),
        backends=SimpleNamespace(cuda=cuda, cudnn=cudnn), cuda=cuda,
        set_num_threads=lambda value: state.update(threads=value),
        get_num_threads=lambda: state["threads"],
        set_float32_matmul_precision=lambda value: state.update(precision=value),
        get_float32_matmul_precision=lambda: state["precision"],
        use_deterministic_algorithms=lambda value: state.update(deterministic=value),
        are_deterministic_algorithms_enabled=lambda: state["deterministic"],
        manual_seed=lambda value: state.update(seed=value),
    )
    protocol = json.loads((ROOT / "protocol-gh200-v1.json").read_text())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", protocol["cuda"]["gpu_uuid"])
    for key, value in probe.RUNTIME_ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    controls = probe.configure_runtime(fake, protocol)
    assert controls["cpu_threads"] == 8
    assert controls["float32_matmul_precision"] == "highest"
    assert controls["deterministic_algorithms"] is True
    assert controls["matmul_allow_tf32"] is False
    assert controls["cudnn_allow_tf32"] is False
    assert controls["fp16_reduced_precision_reduction"] is False
    assert controls["fp16_accumulation"] is False
    assert state["device"] == 0
    assert state["fraction"] == pytest.approx((44 << 30) / (80 << 30))


def test_failure_record_releases_inner_tensor_cache_refs_and_preserves_primary() -> None:
    class Allocation:
        pass

    refs: list[weakref.ReferenceType[Allocation]] = []

    def fail_after_cached_creation() -> None:
        full = Allocation()
        cache = Allocation()
        cached = Allocation()
        refs.extend([weakref.ref(full), weakref.ref(cache), weakref.ref(cached)])
        raise RuntimeError("injected post-cache primary")

    primary: BaseException | None = None
    record: dict[str, str] = {}
    try:
        fail_after_cached_creation()
    except BaseException as error:
        primary = error
        record = probe.failure_record(error)
    gc.collect()
    assert isinstance(primary, RuntimeError)
    assert str(primary) == "injected post-cache primary"
    assert record["error_type"] == "RuntimeError"
    assert record["error"] == "injected post-cache primary"
    assert "fail_after_cached_creation" in record["traceback"]
    assert all(reference() is None for reference in refs)


def test_output_admission_failure_preserves_primary_and_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run-v1"

    def refuse(_protocol: Any, *, admission: bool) -> Any:
        assert admission is True
        raise RuntimeError("admission primary")

    monkeypatch.setattr(probe.guard, "resources", refuse)
    with pytest.raises(RuntimeError, match="admission primary"):
        probe.prepare_owned_output({}, output)
    assert not output.exists()


def test_preexisting_output_is_never_modified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "run-v1"
    output.mkdir()
    sentinel = output / "historical.json"
    sentinel.write_text("frozen\n")
    monkeypatch.setattr(probe.guard, "resources",
                        lambda _protocol, *, admission: {"admission": admission})
    with pytest.raises(FileExistsError):
        probe.prepare_owned_output({}, output)
    assert sentinel.read_text() == "frozen\n"
    assert list(output.iterdir()) == [sentinel]


def test_protocol_is_training_adapter_checkpoint_and_variation_free() -> None:
    path = ROOT / "protocol-gh200-v1.json"
    protocol = json.loads(path.read_text())
    assert protocol["training_authorized"] is False
    assert protocol["adapter_access_allowed"] is False
    assert protocol["checkpoint_access_allowed"] is False
    assert protocol["precision_or_kernel_variation_authorized"] is False
    assert protocol["repeat_count"] == 3
    assert protocol["case_id"] == probe.CASE_ID
    text = path.read_text()
    assert "step-00512.pt" not in text
    assert "step-02048.pt" not in text


@pytest.mark.parametrize(
    ("field", "value"),
    [("adapter_access_allowed", True), ("repeat_count", 2),
     ("precision_or_kernel_variation_authorized", True),
     ("output_root", "/tmp/foreign")],
)
def test_protocol_validator_rejects_hostile_contract_mutation(
    tmp_path: Path, field: str, value: Any
) -> None:
    protocol = json.loads((ROOT / "protocol-gh200-v1.json").read_text())
    protocol[field] = value
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol, sort_keys=True) + "\n")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="frozen diagnostic contract"):
        probe.validate_protocol(path, expected)


def test_plan_predeclares_exact_repeat_and_unchanged_gate() -> None:
    text = (ROOT / "PLAN.md").read_text()
    assert "three times" in text
    assert "does not weaken the original exact-argmax parity gate" in text
    assert "No alternate precision or kernel-shape arm is part of v2" in text


def test_clean_staged_subprocess_imports_full_dependency_closure(tmp_path: Path) -> None:
    import resource_guard

    staged = tmp_path / "code-v1"
    shutil.copytree(ROOT / "upload-v1", staged)
    protocol = json.loads((ROOT / "protocol-gh200-v1.json").read_text())

    def bind(path: Path) -> dict[str, Any]:
        return resource_guard.binding(path.resolve())

    protocol["code"] = {
        key: bind(staged / filename) for key, filename in probe.CODE_FILES.items()
    }
    protocol["manifest"] = bind(staged / "roster-manifest-v1.json")
    protocol["data"] = bind(staged / "cases-v1.json")
    protocol["plan"] = bind(staged / "PLAN.md")
    protocol["original_protocol"] = bind(ROOT.parent / "protocol-gh200-v1.json")
    original = ROOT.parent / "retrieved-v1/gh200/run-v1"
    protocol["failed_evidence"] = [
        bind(original / "FAILED.json"), bind(original / "recipient/stage-error.json")]
    prior = ROOT.parent / "native-parity-diagnostic-v1/retrieved-v1/run-v1"
    protocol["prior_packaging_failure"] = [
        bind(prior / "FAILED.json"), bind(prior / "stage-error.json")]
    local_protocol = staged / "protocol-gh200-v1.json"
    local_protocol.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = hashlib.sha256(local_protocol.read_bytes()).hexdigest()
    isolated = (
        "import runpy,sys; root=sys.argv.pop(1); script=sys.argv.pop(1); "
        "sys.path.insert(0,root); sys.argv=[script,*sys.argv[1:]]; "
        "runpy.run_path(script,run_name='__main__')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", isolated, str(staged),
         str(staged / "parity_probe.py"),
         "--protocol", str(local_protocol), "--protocol-sha256", protocol_sha,
         "--validate-only"],
        text=True, capture_output=True, check=False, timeout=30, cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["gpu_started"] is False
    assert receipt["imported_code_keys"] == list(probe.CODE_FILES)
    assert "mesh_architectures" in receipt["imported_code_keys"]
